import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { AskForm } from './AskForm'

let contentHeight = 44
let width = 600
let notifyResize = () => {}

beforeEach(() => {
  contentHeight = 44
  width = 600
  vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockImplementation(() => contentHeight)
  vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(() => width)
  vi.spyOn(window, 'ResizeObserver').mockImplementation(
    class {
      constructor(callback: () => void) {
        notifyResize = callback
      }
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver,
  )
})

const input = () => screen.getByRole('textbox')

describe('AskForm height', () => {
  it('grows when a narrower box wraps the hint, without a scrollbar', () => {
    render(<AskForm onAsk={vi.fn()} placeholder="很長的提示" />)
    expect(input()).toHaveStyle({ height: '44px' })
    contentHeight = 68
    width = 260
    act(() => notifyResize())
    expect(input()).toHaveStyle({ height: '68px', overflowY: 'hidden' })
  })

  it('refits when the hint changes', () => {
    const { rerender } = render(<AskForm onAsk={vi.fn()} placeholder="短" />)
    contentHeight = 68
    rerender(<AskForm onAsk={vi.fn()} placeholder="很長的提示" />)
    expect(input()).toHaveStyle({ height: '68px' })
  })

  it('scrolls inside only past the maximum height', () => {
    render(<AskForm onAsk={vi.fn()} placeholder="短" />)
    contentHeight = 620
    fireEvent.change(input(), { target: { value: '很長的問題' } })
    expect(input()).toHaveStyle({ height: '200px', overflowY: 'auto' })
  })
})
