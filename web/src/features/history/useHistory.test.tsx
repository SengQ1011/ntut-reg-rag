import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import type { AskRequest, StreamEvent } from '@/api/types'

import { PROGRAM_KEY } from '@/features/program/preference'

import { HISTORY_KEY } from './storage'
import { UNDO_MS, useHistory, type AskFn } from './useHistory'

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

const retrievalEvent: StreamEvent = {
  type: 'retrieval',
  requestId: RID,
  retrieval: fakeRetrieval,
  programs: [],
}
const answerEvent: StreamEvent = { type: 'answer', requestId: RID, answer: fakeAnswer }

const renderWith = (fn: AskFn) =>
  renderHook(({ ask }) => useHistory(ask), { initialProps: { ask: fn } })
type Result = ReturnType<typeof renderWith>['result']
const phases = (result: Result) => result.current.turns.map((turn) => turn.state.phase)

beforeEach(() => {
  window.localStorage.setItem(PROGRAM_KEY, '全部') // 已經選過學制
})
afterEach(() => {
  vi.useRealTimers()
})

describe('useHistory', () => {
  it('goes from retrieving to done and saves the turn', async () => {
    const { fn, calls } = fakeAsk([retrievalEvent, answerEvent])
    const { result } = renderWith(fn)

    act(() => result.current.ask('休學', 3))

    expect(phases(result)).toEqual(['retrieving'])
    await waitFor(() => expect(phases(result)).toEqual(['done']))
    expect(calls[0]?.request).toEqual({ query: '休學', k: 3, default_program: '全部' })
    expect(window.localStorage.getItem(HISTORY_KEY)).toContain('休學')
  })

  it('stops at generating while the answer is pending', async () => {
    const { result } = renderWith(fakeAsk([retrievalEvent, 'hang']).fn)
    act(() => result.current.ask('休學', 5))
    await waitFor(() => expect(phases(result)).toEqual(['generating']))
    expect(result.current.busy).toBe(true)
  })

  it('a new question aborts the running one and keeps it in the list', async () => {
    const slow = fakeAsk([retrievalEvent, 'hang'])
    const { result, rerender } = renderWith(slow.fn)
    act(() => result.current.ask('第一題', 5))
    await waitFor(() => expect(phases(result)).toEqual(['generating']))

    rerender({ ask: fakeAsk([retrievalEvent, answerEvent]).fn })
    act(() => result.current.ask('第二題', 5))

    await waitFor(() => expect(phases(result)).toEqual(['aborted', 'done']))
    expect(slow.calls[0]?.signal?.aborted).toBe(true)
  })

  it('retries the same question in place', async () => {
    const failing = fakeAsk([retrievalEvent, new ApiError(502, '格式有誤', true, RID)])
    const { result, rerender } = renderWith(failing.fn)
    act(() => result.current.ask('休學', 7))
    await waitFor(() => expect(phases(result)).toEqual(['error']))
    const { id } = result.current.turns[0]!

    const ok = fakeAsk([retrievalEvent, answerEvent])
    rerender({ ask: ok.fn })
    act(() => result.current.retry(id))

    await waitFor(() => expect(phases(result)).toEqual(['done']))
    expect(ok.calls[0]?.request).toEqual({ query: '休學', k: 7, default_program: '全部' })
  })

  it('turns unexpected errors into a generic ApiError', async () => {
    const fn: AskFn = async function* () {
      yield retrievalEvent
      throw new SyntaxError('Unexpected token')
    }
    const { result } = renderWith(fn)
    act(() => result.current.ask('休學', 5))
    await waitFor(() => expect(phases(result)).toEqual(['error']))
    const state = result.current.turns[0]?.state
    expect(state?.phase === 'error' && state.error).toMatchObject({ status: 0 })
  })

  it('aborts the request on unmount', () => {
    const { fn, calls } = fakeAsk(['hang'])
    const { result, unmount } = renderWith(fn)
    act(() => result.current.ask('休學', 5))
    unmount()
    expect(calls[0]?.signal?.aborted).toBe(true)
  })

  it('deletes the record as soon as it is cleared, so a reload cannot bring it back', async () => {
    const { result } = renderWith(fakeAsk([retrievalEvent, answerEvent]).fn)
    act(() => result.current.ask('休學', 5))
    await waitFor(() => expect(phases(result)).toEqual(['done']))

    vi.useFakeTimers()
    act(() => result.current.clear())
    expect(result.current).toMatchObject({ turns: [], canUndo: true })
    expect(window.localStorage.getItem(HISTORY_KEY)).toBeNull()
    expect(renderWith(fakeAsk([]).fn).result.current.turns).toEqual([])
    act(() => vi.advanceTimersByTime(UNDO_MS - 1))
    expect(result.current.canUndo).toBe(true)
    act(() => vi.advanceTimersByTime(1))
    expect(result.current.canUndo).toBe(false)
  })

  it('undo cancels the timer and writes the record back', async () => {
    const { result } = renderWith(fakeAsk([retrievalEvent, answerEvent]).fn)
    act(() => result.current.ask('休學', 5))
    await waitFor(() => expect(phases(result)).toEqual(['done']))

    vi.useFakeTimers()
    act(() => result.current.clear())
    act(() => result.current.undo())
    act(() => vi.advanceTimersByTime(UNDO_MS * 2))
    expect(phases(result)).toEqual(['done'])
    expect(window.localStorage.getItem(HISTORY_KEY)).not.toBeNull()
  })

  it('a new question during the undo time leaves no trace of the old record', async () => {
    const { result, rerender } = renderWith(fakeAsk([retrievalEvent, answerEvent]).fn)
    act(() => result.current.ask('舊題', 5))
    await waitFor(() => expect(phases(result)).toEqual(['done']))
    act(() => result.current.clear())

    rerender({ ask: fakeAsk(['hang']).fn })
    act(() => result.current.ask('新題', 5))

    expect(window.localStorage.getItem(HISTORY_KEY)).not.toContain('舊題')
    expect(result.current.turns.map((turn) => turn.query)).toEqual(['新題'])
  })
})

describe('useHistory reload while answering', () => {
  const reload = (fn: AskFn) => renderWith(fn).result

  it('keeps the question and lets the user ask it again', async () => {
    const { result } = renderWith(fakeAsk([retrievalEvent, 'hang']).fn)
    act(() => result.current.ask('休學', 7))
    await waitFor(() => expect(phases(result)).toEqual(['generating']))

    const ok = fakeAsk([retrievalEvent, answerEvent])
    const reloaded = reload(ok.fn)
    expect(reloaded.current.turns.map((turn) => turn.query)).toEqual(['休學'])
    expect(phases(reloaded)).toEqual(['error'])
    expect(reloaded.current.busy).toBe(false)
    expect(ok.calls).toHaveLength(0) // 不自動重送

    act(() => reloaded.current.retry(reloaded.current.turns[0]!.id))
    await waitFor(() => expect(phases(reloaded)).toEqual(['done']))
    expect(ok.calls[0]?.request).toEqual({ query: '休學', k: 7, default_program: '全部' })
    expect(phases(reload(ok.fn))).toEqual(['done'])
  })

  it('still keeps it after a second reload', () => {
    const { result } = renderWith(fakeAsk(['hang']).fn)
    act(() => result.current.ask('休學', 5))
    reload(fakeAsk([]).fn)
    expect(phases(reload(fakeAsk([]).fn))).toEqual(['error'])
  })

  it('forgets a question that a newer one replaced', async () => {
    const { result, rerender } = renderWith(fakeAsk(['hang']).fn)
    act(() => result.current.ask('第一題', 5))
    rerender({ ask: fakeAsk([retrievalEvent, answerEvent]).fn })
    act(() => result.current.ask('第二題', 5))
    await waitFor(() => expect(phases(result)).toEqual(['aborted', 'done']))

    expect(reload(fakeAsk([]).fn).current.turns.map((turn) => turn.query)).toEqual(['第二題'])
  })
})

describe('useHistory clarify', () => {
  const clarifyEvent: StreamEvent = {
    type: 'clarify',
    requestId: RID,
    options: ['大學部', '研究所'],
  }

  it('choosing a program resends the same question with it, and retry keeps it', async () => {
    const first = fakeAsk([retrievalEvent, clarifyEvent])
    const { result, rerender } = renderWith(first.fn)
    act(() => result.current.ask('學分', 5))
    await waitFor(() => expect(phases(result)).toEqual(['clarify']))
    expect(first.calls[0]?.request).toEqual({ query: '學分', k: 5, default_program: '全部' })

    const second = fakeAsk([retrievalEvent, new ApiError(503, '模型服務暫時無法使用', true, RID)])
    rerender({ ask: second.fn })
    const id = result.current.turns[0]!.id
    act(() => result.current.choose(id, '大學部'))
    await waitFor(() => expect(phases(result)).toEqual(['error']))
    expect(second.calls[0]?.request).toEqual({
      query: '學分',
      k: 5,
      program: '大學部',
      default_program: '全部',
    })

    const third = fakeAsk([retrievalEvent, answerEvent])
    rerender({ ask: third.fn })
    act(() => result.current.retry(id))
    await waitFor(() => expect(phases(result)).toEqual(['done']))
    expect(third.calls[0]?.request).toEqual({
      query: '學分',
      k: 5,
      program: '大學部',
      default_program: '全部',
    })
    expect(window.localStorage.getItem(HISTORY_KEY)).toContain('大學部')
  })

  it('rechoose shows the options again without sending a request', async () => {
    const { fn, calls } = fakeAsk([retrievalEvent, clarifyEvent])
    const { result, rerender } = renderWith(fn)
    act(() => result.current.ask('學分', 5))
    await waitFor(() => expect(phases(result)).toEqual(['clarify']))
    rerender({ ask: fakeAsk([retrievalEvent, answerEvent]).fn })
    const id = result.current.turns[0]!.id
    act(() => result.current.choose(id, '全部'))
    await waitFor(() => expect(phases(result)).toEqual(['done']))

    act(() => result.current.rechoose(id))

    expect(phases(result)).toEqual(['clarify'])
    expect(calls).toHaveLength(1)
    // 還沒選新學制就重新整理：舊回答要還在
    const reloaded = renderWith(fn)
    expect(phases(reloaded.result)).toEqual(['done'])
    expect(reloaded.result.current.turns[0]?.program).toBe('全部')

    act(() => result.current.cancelRechoose(id))
    expect(phases(result)).toEqual(['done'])
  })
})

describe('useHistory first use', () => {
  it('asks for the program once, remembers it, then sends the question', async () => {
    window.localStorage.removeItem(PROGRAM_KEY)
    const { fn, calls } = fakeAsk([retrievalEvent, answerEvent])
    const { result } = renderWith(fn)

    act(() => result.current.ask('學分', 5))
    expect(phases(result)).toEqual(['clarify'])
    expect(calls).toHaveLength(0)

    act(() => result.current.choose(result.current.turns[0]!.id, '大學部'))
    await waitFor(() => expect(phases(result)).toEqual(['done']))
    expect(calls[0]?.request).toEqual({ query: '學分', k: 5, default_program: '大學部' })
    expect(result.current.defaultProgram).toBe('大學部')
    expect(window.localStorage.getItem(PROGRAM_KEY)).toBe('大學部')

    act(() => result.current.ask('下一題', 5))
    await waitFor(() => expect(calls).toHaveLength(2))
    expect(calls[1]?.request).toEqual({ query: '下一題', k: 5, default_program: '大學部' })
  })

  it('uses the new default after it is changed', async () => {
    const { fn, calls } = fakeAsk([retrievalEvent, answerEvent])
    const { result } = renderWith(fn)

    act(() => result.current.setDefaultProgram('研究所'))
    act(() => result.current.ask('學分', 5))

    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]?.request).toEqual({ query: '學分', k: 5, default_program: '研究所' })
  })
})
