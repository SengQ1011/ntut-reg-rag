import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Turn } from '@/features/history/historyState'

import { useThreadScroll } from './useThreadScroll'

const turn = (id: string, phase: 'retrieving' | 'aborted' = 'aborted'): Turn => ({
  id,
  query: id,
  k: 5,
  restored: false,
  state:
    phase === 'aborted' ? { phase, query: id, k: 5 } : { phase, query: id, k: 5, startedAt: 0 },
})

/** jsdom 不排版，位置和高度自己給：每題 400px，可視範圍 500px。 */
function fakeScroller(count: number) {
  const scroller = document.createElement('div')
  for (let index = 0; index < count; index += 1) {
    const node = document.createElement('section')
    node.setAttribute('data-turn', '')
    Object.defineProperty(node, 'offsetTop', { value: index * 400 })
    scroller.append(node)
  }
  Object.defineProperty(scroller, 'clientHeight', { value: 500 })
  Object.defineProperty(scroller, 'scrollHeight', { value: count * 400 })
  scroller.scrollTo = vi.fn()
  return scroller
}

const render = (scroller: HTMLElement, turns: Turn[]) => {
  const ref = { current: scroller }
  return renderHook(({ list }) => useThreadScroll(ref, list), { initialProps: { list: turns } })
}

const THREE = [turn('fake-a'), turn('fake-b'), turn('fake-c')]

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('useThreadScroll', () => {
  it('starts at the bottom with the last turn active', () => {
    const scroller = fakeScroller(3)
    const { result } = render(scroller, THREE)

    expect(result.current.active).toBe(2)
    expect(result.current.scrolling).toBe(false)
  })

  it('follows the scroll position and marks scrolling until idle', () => {
    const scroller = fakeScroller(3)
    const { result } = render(scroller, THREE)

    scroller.scrollTop = 0
    act(() => result.current.onScroll())
    expect(result.current).toMatchObject({ active: 0, scrolling: true })

    act(() => vi.advanceTimersByTime(1800))
    expect(result.current.scrolling).toBe(false)
  })

  it('jumps to a turn and ignores scroll positions while moving there', () => {
    const scroller = fakeScroller(3)
    const { result } = render(scroller, THREE)

    act(() => result.current.jump(1))
    expect(scroller.scrollTo).toHaveBeenCalledWith({ top: 384, behavior: 'auto' })
    scroller.scrollTop = 0
    act(() => result.current.onScroll())
    expect(result.current.active).toBe(1)

    act(() => vi.advanceTimersByTime(700))
    act(() => result.current.onScroll())
    expect(result.current.active).toBe(0)
  })

  it('leaves the position alone when the reader scrolled away', () => {
    const scroller = fakeScroller(3)
    const { result, rerender } = render(scroller, THREE)
    scroller.scrollTop = 0
    act(() => result.current.onScroll())

    rerender({ list: [...THREE.slice(0, 2), turn('fake-c', 'retrieving')] })

    expect(scroller.scrollTop).toBe(0)
  })

  it('shows the latest question from its top when its card changes at the bottom', () => {
    const scroller = fakeScroller(3)
    const { rerender } = render(scroller, THREE)

    rerender({ list: [...THREE.slice(0, 2), turn('fake-c', 'retrieving')] })

    expect(scroller.scrollTop).toBe(744)
  })
})
