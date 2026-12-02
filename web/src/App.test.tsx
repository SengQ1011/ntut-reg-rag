import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'

import App from './App'

const RID = '0123456789abcdef0123456789abcdef'

function sse(...events: [string, unknown][]): string {
  return events
    .map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
    .join('')
}

function serve(...bodies: string[]) {
  const fetchMock = vi.fn()
  for (const body of bodies) {
    fetchMock.mockResolvedValueOnce(
      new Response(body, { status: 200, headers: { 'X-Request-ID': RID } }),
    )
  }
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('App', () => {
  it('asks a question and shows the answer with its citation', async () => {
    const fetchMock = serve(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['answer', { request_id: RID, answer: fakeAnswer }],
      ),
    )
    const user = userEvent.setup()
    render(<App />)

    await user.type(screen.getByLabelText('輸入你的校規問題'), '  休學最多可以休幾年？{Enter}')

    expect(await screen.findByText(fakeAnswer.answer)).toBeInTheDocument()
    expect(screen.getByText('引用條文')).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[0]?.[1].body)).toEqual({
      query: '休學最多可以休幾年？',
      k: 5,
    })
  })

  it('clears the input after submitting', async () => {
    serve(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['answer', { request_id: RID, answer: fakeAnswer }],
      ),
    )
    const user = userEvent.setup()
    render(<App />)
    const input = screen.getByLabelText('輸入你的校規問題')

    await user.type(input, '休學最多可以休幾年？{Enter}')

    expect(input).toHaveValue('')
    expect(screen.getByRole('button', { name: '送出' })).toBeDisabled()
  })

  it('shows a retry button for a 502 and retries the same question', async () => {
    const error = {
      request_id: RID,
      status: 502,
      detail: '模型回答格式有誤，請再試一次',
      retryable: true,
    }
    const fetchMock = serve(
      sse(['retrieval', { request_id: RID, retrieval: fakeRetrieval }], ['error', error]),
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
        ['answer', { request_id: RID, answer: fakeAnswer }],
      ),
    )
    const user = userEvent.setup()
    render(<App />)

    await user.type(screen.getByLabelText('輸入你的校規問題'), '休學{Enter}')
    await user.click(await screen.findByRole('button', { name: '用同一題重試' }))

    expect(await screen.findByText(fakeAnswer.answer)).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock.mock.calls[1]?.[1].body).toBe(fetchMock.mock.calls[0]?.[1].body)
  })

  it('does not submit a blank question', async () => {
    const fetchMock = serve()
    const user = userEvent.setup()
    render(<App />)

    await user.type(screen.getByLabelText('輸入你的校規問題'), '   {Enter}')

    expect(fetchMock).not.toHaveBeenCalled()
    expect(screen.getByLabelText('輸入你的校規問題')).toHaveValue('   ')
    expect(screen.getByRole('button', { name: '送出' })).toBeDisabled()
  })
})
