import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError, askStream, sendFeedback } from './client'
import { fakeAnswer, fakeRetrieval } from './fixtures'

const RID = '0123456789abcdef0123456789abcdef'

function sse(...events: [string, unknown][]): string {
  return events
    .map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
    .join('')
}

function mockFetch(body: string | null, init: ResponseInit = {}) {
  const fetchMock = vi.fn(
    async () =>
      new Response(body, {
        status: 200,
        headers: { 'X-Request-ID': RID, 'Content-Type': 'text/event-stream' },
        ...init,
      }),
  )
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

async function collect(gen: AsyncGenerator<unknown>) {
  const out = []
  for await (const item of gen) out.push(item)
  return out
}

async function errorOf(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise
  } catch (error) {
    if (error instanceof ApiError) return error
    throw error
  }
  throw new Error('預期丟出 ApiError')
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('askStream', () => {
  it('yields retrieval then answer', async () => {
    const fetchMock = mockFetch(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['answer', { request_id: RID, answer: fakeAnswer }],
      ),
    )

    const events = await collect(askStream({ query: '休學', k: 3 }))

    expect(events).toEqual([
      { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval, programs: [] },
      { type: 'answer', requestId: RID, answer: fakeAnswer },
    ])
    expect(fetchMock).toHaveBeenCalledWith(
      '/ask/stream',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ query: '休學', k: 3 }) }),
    )
  })

  it('turns an error event into ApiError after the retrieval event', async () => {
    mockFetch(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['error', { request_id: RID, status: 502, detail: '模型回答格式有誤', retryable: true }],
      ),
    )
    const seen: unknown[] = []

    const error = await errorOf(
      (async () => {
        for await (const event of askStream({ query: '休學', k: 5 })) seen.push(event)
      })(),
    )

    expect(seen).toHaveLength(1)
    expect(error).toMatchObject({ status: 502, detail: '模型回答格式有誤', retryable: true })
    expect(error.requestId).toBe(RID)
  })

  it('uses the string detail of a non-streaming HTTP error', async () => {
    mockFetch(JSON.stringify({ detail: '檢索筆數太多' }), { status: 422 })
    const error = await errorOf(collect(askStream({ query: '休學', k: 20 })))
    expect(error).toMatchObject({ status: 422, detail: '檢索筆數太多', retryable: false })
    expect(error.requestId).toBe(RID)
  })

  it.each([
    [500, false],
    [502, true],
    [503, true],
  ])('a non-streaming HTTP %i has retryable %s', async (status, retryable) => {
    mockFetch(JSON.stringify({ detail: '出錯了' }), { status })
    const error = await errorOf(collect(askStream({ query: '休學', k: 5 })))
    expect(error).toMatchObject({ status, retryable })
  })

  it('replaces pydantic validation details with a readable message', async () => {
    mockFetch(JSON.stringify({ detail: [{ loc: ['body', 'query'], msg: 'too long' }] }), {
      status: 422,
    })
    const error = await errorOf(collect(askStream({ query: 'x', k: 5 })))
    expect(error.detail).toMatch(/500 字/)
  })

  it('reports a network failure without a request id', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      }),
    )
    const error = await errorOf(collect(askStream({ query: '休學', k: 5 })))
    expect(error).toMatchObject({ status: 0, retryable: true, requestId: null })
  })

  it('reports a stream that ends without an answer', async () => {
    mockFetch(sse(['retrieval', { request_id: RID, retrieval: fakeRetrieval }]))
    const error = await errorOf(collect(askStream({ query: '休學', k: 5 })))
    expect(error).toMatchObject({ status: 0, retryable: true, requestId: RID })
  })

  it('reports a connection that breaks halfway as retryable', async () => {
    const body = new ReadableStream({
      pull: (controller) => controller.error(new TypeError('network error')),
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(body, { headers: { 'X-Request-ID': RID } })),
    )
    const error = await errorOf(collect(askStream({ query: '休學', k: 5 })))
    expect(error).toMatchObject({ status: 0, retryable: true, requestId: RID })
  })

  it('lets an abort propagate as AbortError, not ApiError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new DOMException('aborted', 'AbortError')
      }),
    )
    await expect(collect(askStream({ query: '休學', k: 5 }))).rejects.toMatchObject({
      name: 'AbortError',
    })
  })
})

describe('sendFeedback', () => {
  it('posts the feedback body', async () => {
    const fetchMock = mockFetch(null, { status: 204 }) // 204 不能帶 body，連空字串都不行
    await sendFeedback({ request_id: RID, rating: 'down', reason: 'wrong_citation' })
    expect(fetchMock).toHaveBeenCalledWith(
      '/feedback',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ request_id: RID, rating: 'down', reason: 'wrong_citation' }),
      }),
    )
  })

  it('throws ApiError when the server rejects it', async () => {
    mockFetch(JSON.stringify({ detail: [] }), { status: 422 })
    await expect(sendFeedback({ request_id: RID, rating: 'up' })).rejects.toBeInstanceOf(ApiError)
  })
})

describe('askStream clarify', () => {
  it('yields clarify and stops, without an answer', async () => {
    mockFetch(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['clarify', { request_id: RID, options: ['大學部', '研究所'] }],
      ),
    )

    const events = await collect(askStream({ query: '學分', k: 5 }))

    expect(events.at(-1)).toEqual({
      type: 'clarify',
      requestId: RID,
      options: ['大學部', '研究所'],
    })
  })

  it('sends the chosen program', async () => {
    const fetchMock = mockFetch(sse(['answer', { request_id: RID, answer: fakeAnswer }]))
    await collect(askStream({ query: '學分', k: 5, program: '五專部' }))
    const init = fetchMock.mock.calls[0]?.at(1) as RequestInit | undefined
    expect(JSON.parse(String(init?.body))).toEqual({ query: '學分', k: 5, program: '五專部' })
  })
})
