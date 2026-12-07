import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { Feedback } from './Feedback'

const RID = '0123456789abcdef0123456789abcdef'

function serve(...statuses: number[]) {
  const fetchMock = vi.fn()
  for (const status of statuses) {
    fetchMock.mockResolvedValueOnce(
      status === 204 ? new Response(null, { status }) : new Response('{}', { status }),
    )
  }
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

const sentBody = (fetchMock: ReturnType<typeof vi.fn>, call = 0) =>
  JSON.parse(fetchMock.mock.calls[call]?.[1].body)

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('Feedback', () => {
  it('sends a thumbs up right away and thanks the user', async () => {
    const fetchMock = serve(204)
    const user = userEvent.setup()
    render(<Feedback requestId={RID} refused={false} />)

    await user.click(screen.getByRole('button', { name: '有幫助' }))

    expect(await screen.findByText('謝謝你的回饋！')).toBeInTheDocument()
    expect(sentBody(fetchMock)).toEqual({ request_id: RID, rating: 'up' })
    expect(screen.queryByRole('button', { name: '有幫助' })).not.toBeInTheDocument()
  })

  it('asks why on thumbs down and sends the reason and comment', async () => {
    const fetchMock = serve(204)
    const user = userEvent.setup()
    render(<Feedback requestId={RID} refused={false} />)

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    expect(fetchMock).not.toHaveBeenCalled()
    expect(screen.queryByRole('radio', { name: /校規其實有規定/ })).not.toBeInTheDocument()

    await user.click(screen.getByRole('radio', { name: '引用的條文不對' }))
    await user.type(screen.getByLabelText('補充說明（選填）'), '  應該是第 38 條  ')
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    expect(await screen.findByText('謝謝你的回饋！')).toBeInTheDocument()
    expect(sentBody(fetchMock)).toEqual({
      request_id: RID,
      rating: 'down',
      reason: 'wrong_citation',
      comment: '應該是第 38 條',
    })
  })

  it('allows thumbs down without a reason or comment', async () => {
    const fetchMock = serve(204)
    const user = userEvent.setup()
    render(<Feedback requestId={RID} refused={false} />)

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    await screen.findByText('謝謝你的回饋！')
    expect(sentBody(fetchMock)).toEqual({ request_id: RID, rating: 'down' })
  })

  it('offers "should have answered" only for a refused answer', async () => {
    serve()
    const user = userEvent.setup()
    render(<Feedback requestId={RID} refused />)

    await user.click(screen.getByRole('button', { name: '沒幫助' }))

    expect(screen.getByRole('radio', { name: /校規其實有規定/ })).toBeInTheDocument()
    expect(screen.queryByRole('radio', { name: '回答內容錯誤' })).not.toBeInTheDocument()
    expect(screen.queryByRole('radio', { name: /硬回答/ })).not.toBeInTheDocument()
  })

  it('keeps the form and shows an error when sending fails, then retries', async () => {
    const fetchMock = serve(500, 204)
    const user = userEvent.setup()
    render(<Feedback requestId={RID} refused={false} />)

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    await user.click(screen.getByRole('radio', { name: '回答內容錯誤' }))
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('回饋沒有送出')
    expect(screen.getByRole('radio', { name: '回答內容錯誤' })).toBeChecked()

    await user.click(screen.getByRole('button', { name: '送出回饋' }))
    expect(await screen.findByText('謝謝你的回饋！')).toBeInTheDocument()
    expect(sentBody(fetchMock, 1)).toEqual(sentBody(fetchMock, 0))
  })
})
