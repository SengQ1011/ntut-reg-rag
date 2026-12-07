import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import type { AskRequest, StreamEvent } from '@/api/types'

import { useAsk, type AskFn } from './useAsk'

const RID = 'rid'

/** 假的 askStream：照給的步驟交出事件，記下每次的請求與 signal。 */
function fakeAsk(steps: (StreamEvent | ApiError | 'hang')[]) {
  const calls: { request: AskRequest; signal: AbortSignal | undefined }[] = []
  const fn: AskFn = async function* (request, signal) {
    calls.push({ request, signal })
    for (const step of steps) {
      if (step === 'hang') {
        await new Promise((_, reject) =>
          signal?.addEventListener('abort', () =>
            reject(new DOMException('aborted', 'AbortError')),
          ),
        )
      } else if (step instanceof ApiError) {
        throw step
      } else {
        yield step
      }
    }
  }
  return { fn, calls }
}

const retrievalEvent: StreamEvent = { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval }
const answerEvent: StreamEvent = { type: 'answer', requestId: RID, answer: fakeAnswer }

describe('useAsk', () => {
  it('goes from retrieving to done', async () => {
    const { fn, calls } = fakeAsk([retrievalEvent, answerEvent])
    const { result } = renderHook(() => useAsk(fn))

    act(() => {
      void result.current.ask('休學', 3)
    })

    await waitFor(() => expect(result.current.state.phase).toBe('done'))
    expect(calls[0]?.request).toEqual({ query: '休學', k: 3 })
  })

  it('stops at generating while the answer is pending', async () => {
    const { fn } = fakeAsk([retrievalEvent, 'hang'])
    const { result } = renderHook(() => useAsk(fn))

    act(() => {
      void result.current.ask('休學', 5)
    })

    await waitFor(() => expect(result.current.state.phase).toBe('generating'))
  })

  it('a new question aborts the previous one and ignores its result', async () => {
    const slow = fakeAsk([retrievalEvent, 'hang'])
    const { result, rerender } = renderHook(({ fn }) => useAsk(fn), {
      initialProps: { fn: slow.fn },
    })
    act(() => {
      void result.current.ask('第一題', 5)
    })
    await waitFor(() => expect(result.current.state.phase).toBe('generating'))

    const fast = fakeAsk([retrievalEvent, answerEvent])
    rerender({ fn: fast.fn })
    act(() => {
      void result.current.ask('第二題', 5)
    })

    await waitFor(() => expect(result.current.state.phase).toBe('done'))
    expect(slow.calls[0]?.signal?.aborted).toBe(true)
    expect(result.current.state).toMatchObject({ query: '第二題' })
  })

  it('keeps the error and retries the same question', async () => {
    const failing = fakeAsk([retrievalEvent, new ApiError(502, '格式有誤', true, RID)])
    const { result, rerender } = renderHook(({ fn }) => useAsk(fn), {
      initialProps: { fn: failing.fn },
    })
    act(() => {
      void result.current.ask('休學', 7)
    })
    await waitFor(() => expect(result.current.state.phase).toBe('error'))

    const ok = fakeAsk([retrievalEvent, answerEvent])
    rerender({ fn: ok.fn })
    act(() => {
      void result.current.retry()
    })

    await waitFor(() => expect(result.current.state.phase).toBe('done'))
    expect(ok.calls[0]?.request).toEqual({ query: '休學', k: 7 })
  })

  it('turns unexpected errors into a generic ApiError', async () => {
    const fn: AskFn = async function* () {
      yield retrievalEvent
      throw new SyntaxError('Unexpected token')
    }
    const { result } = renderHook(() => useAsk(fn))

    act(() => {
      void result.current.ask('休學', 5)
    })

    await waitFor(() => expect(result.current.state.phase).toBe('error'))
    const { state } = result.current
    expect(state.phase === 'error' && state.error).toMatchObject({ status: 0 })
  })

  it('aborts the request on unmount', async () => {
    const { fn, calls } = fakeAsk(['hang'])
    const { result, unmount } = renderHook(() => useAsk(fn))
    act(() => {
      void result.current.ask('休學', 5)
    })

    unmount()

    expect(calls[0]?.signal?.aborted).toBe(true)
  })
})
