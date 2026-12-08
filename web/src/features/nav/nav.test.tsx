import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { JumpPill } from './JumpPill'
import { QuestionRail } from './QuestionRail'

const questions = ['題一', '題二', '題三']

describe('QuestionRail', () => {
  it('lists every question, marks the current one and jumps', async () => {
    const onJump = vi.fn()
    render(<QuestionRail questions={questions} active={2} scrolling onJump={onJump} />)
    const links = screen.getAllByRole('link')
    expect(links).toHaveLength(3)
    expect(links[2]).toHaveAttribute('aria-current', 'true')
    expect(links[0]).toHaveAttribute('href', '#turn-1')

    await userEvent.setup().click(screen.getByRole('link', { name: '第 1 題：題一' }))
    expect(onJump).toHaveBeenCalledWith(0)
  })
})

describe('JumpPill', () => {
  function setup(active: number) {
    const onJump = vi.fn()
    render(<JumpPill questions={questions} active={active} onJump={onJump} />)
    return { onJump, user: userEvent.setup() }
  }
  const button = (name: string | RegExp) => screen.getByRole('button', { name })

  it('moves to the previous and next question', async () => {
    const { onJump, user } = setup(1)
    expect(button(/第 2 \/ 3 題/)).toBeInTheDocument()
    await user.click(button('上一題'))
    await user.click(button('下一題'))
    expect(onJump.mock.calls).toEqual([[0], [2]])
  })

  it('cannot go before the first question', async () => {
    const { onJump, user } = setup(0)
    expect(button('上一題')).toHaveAttribute('aria-disabled', 'true')
    await user.click(button('上一題'))
    expect(onJump).not.toHaveBeenCalled()
  })

  it('opens the list, jumps and closes it', async () => {
    const { onJump, user } = setup(1)
    await user.click(button(/展開題目清單/))
    expect(screen.getByRole('dialog', { name: '跳到哪一題' })).toBeInTheDocument()
    expect(button(/2s*題二/)).toHaveAttribute('aria-current', 'true')

    await user.click(button(/1s*題一/))
    expect(onJump).toHaveBeenCalledWith(0)
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })

  it.each(['button', 'escape'])('closes with %s', async (how) => {
    const { user } = setup(1)
    await user.click(button(/展開題目清單/))
    if (how === 'button') await user.click(button('關閉題目清單'))
    else await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
  })
})
