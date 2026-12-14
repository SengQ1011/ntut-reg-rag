import { render, screen, waitFor } from '@testing-library/react'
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

function setup(refused = false) {
  const onToast = vi.fn()
  render(<Feedback requestId={RID} refused={refused} answerText="回答" onToast={onToast} />)
  return { user: userEvent.setup(), onToast }
}

describe('Feedback', () => {
  it('sends a thumbs up right away and thanks the user', async () => {
    const fetchMock = serve(204)
    const { user, onToast } = setup()

    await user.click(screen.getByRole('button', { name: '有幫助' }))

    await waitFor(() => expect(onToast).toHaveBeenCalledWith('感謝回饋'))
    expect(sentBody(fetchMock)).toEqual({ request_id: RID, rating: 'up' })

    await user.click(screen.getByRole('button', { name: '有幫助' }))
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('asks why on thumbs down and sends the reason and comment', async () => {
    const fetchMock = serve(204)
    const { user, onToast } = setup()

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    expect(fetchMock).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /校規其實有規定/ })).not.toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: '引用的條文不對' }))
    await user.type(screen.getByLabelText('補充說明（選填）'), '  應該是第 38 條  ')
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    await waitFor(() => expect(onToast).toHaveBeenCalledWith('感謝回饋，我們會參考改進'))
    expect(sentBody(fetchMock)).toEqual({
      request_id: RID,
      rating: 'down',
      reason: 'wrong_citation',
      comment: '應該是第 38 條',
    })
  })

  it('allows thumbs down without a reason or comment', async () => {
    const fetchMock = serve(204)
    const { user, onToast } = setup()

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    await waitFor(() => expect(onToast).toHaveBeenCalledWith('感謝回饋，我們會參考改進'))
    expect(sentBody(fetchMock)).toEqual({ request_id: RID, rating: 'down' })
  })

  it('offers "should have answered" only for a refused answer', async () => {
    serve()
    const { user } = setup(true)

    await user.click(screen.getByRole('button', { name: '沒幫助' }))

    expect(screen.getByRole('button', { name: /校規其實有規定/ })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '回答內容錯誤' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /硬回答/ })).not.toBeInTheDocument()
  })

  it('keeps the form and shows an error when sending fails, then retries', async () => {
    const fetchMock = serve(500, 204)
    const { user, onToast } = setup()

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    await user.click(screen.getByRole('button', { name: '回答內容錯誤' }))
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    await waitFor(() => expect(onToast).toHaveBeenCalledWith('回饋沒有送出，請再試一次'))
    expect(screen.getByRole('button', { name: '回答內容錯誤' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )

    await user.click(screen.getByRole('button', { name: '送出回饋' }))
    await waitFor(() => expect(onToast).toHaveBeenCalledWith('感謝回饋，我們會參考改進'))
    expect(sentBody(fetchMock, 1)).toEqual(sentBody(fetchMock, 0))
  })

  it('lets the user unselect a reason', async () => {
    const fetchMock = serve(204)
    const { user, onToast } = setup()

    await user.click(screen.getByRole('button', { name: '沒幫助' }))
    await user.click(screen.getByRole('button', { name: '其他' }))
    await user.click(screen.getByRole('button', { name: '其他' }))
    await user.click(screen.getByRole('button', { name: '送出回饋' }))

    await waitFor(() => expect(onToast).toHaveBeenCalled())
    expect(sentBody(fetchMock)).toEqual({ request_id: RID, rating: 'down' })
  })

  it('scrolls the reason form into view when it opens, not when it closes', async () => {
    const scroll = vi.spyOn(Element.prototype, 'scrollIntoView')
    const { user } = setup()
    const down = screen.getByRole('button', { name: '沒幫助' })

    await user.click(down)
    await waitFor(() => expect(scroll).toHaveBeenCalledWith({ block: 'nearest', behavior: 'auto' }))
    expect(scroll.mock.contexts[0]).toContainElement(
      screen.getByRole('button', { name: '送出回饋' }),
    )

    await user.click(down)
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(scroll).toHaveBeenCalledTimes(1)
    scroll.mockRestore()
  })

  it('copies the answer', async () => {
    const { user, onToast } = setup()
    await user.click(screen.getByRole('button', { name: '複製回答' }))
    await waitFor(() => expect(onToast).toHaveBeenCalledWith('已複製回答'))
    expect(await navigator.clipboard.readText()).toBe('回答')
  })
})
