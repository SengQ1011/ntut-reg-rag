import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useClearAnimation } from './useClearAnimation'

function rect(top: number, bottom: number): DOMRect {
  return { top, bottom } as DOMRect
}

/** 對話區可視範圍 0–500，三張卡片：第一張在畫面外。 */
function buildScroller() {
  const scroller = document.createElement('div')
  scroller.innerHTML = '<main><section><p></p><p></p></section><section><p></p></section></main>'
  scroller.getBoundingClientRect = () => rect(0, 500)
  const cards = [...scroller.querySelectorAll<HTMLElement>('p')]
  const spots = [rect(-200, -50), rect(50, 200), rect(250, 400)]
  cards.forEach((card, index) => {
    card.getBoundingClientRect = () => spots[index]!
  })
  return { scroller, cards }
}

function setup(reduced: boolean) {
  window.matchMedia = () => ({ matches: reduced }) as unknown as MediaQueryList
  const { scroller, cards } = buildScroller()
  const clear = vi.fn()
  const ref = { current: scroller }
  const { result } = renderHook(() => useClearAnimation(ref, clear, 2))
  return { result, cards, clear }
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('useClearAnimation', () => {
  it('clears right away with reduced motion', () => {
    const { result, clear } = setup(true)
    act(() => result.current.start())
    expect(clear).toHaveBeenCalledTimes(1)
    expect(result.current.phase).toBe('idle')
  })

  it('drops the newest card first and hides the ones off screen', () => {
    const { result, cards } = setup(false)
    act(() => result.current.start())
    expect(result.current.phase).toBe('falling')
    expect(cards[0]?.style.opacity).toBe('0')
    expect(cards[2]?.style.animationDelay).toBe('0s')
    expect(cards[1]?.style.animationDelay).toBe('0.07s')
    expect(cards[2]?.style.getPropertyValue('--fall-rotate')).toBe('7deg')
    expect(cards[1]?.style.getPropertyValue('--fall-rotate')).toBe('-5deg')
  })

  it('clears shortly after the last card lands', () => {
    const { result, cards, clear } = setup(false)
    act(() => result.current.start())
    cards[1]?.dispatchEvent(new Event('animationend'))
    act(() => vi.advanceTimersByTime(119))
    expect(clear).not.toHaveBeenCalled()
    act(() => vi.advanceTimersByTime(1))
    expect(clear).toHaveBeenCalledTimes(1)
  })

  it('falls back after 3 seconds without animationend', () => {
    const { result, clear } = setup(false)
    act(() => result.current.start())
    act(() => vi.advanceTimersByTime(3000))
    expect(clear).toHaveBeenCalledTimes(1)
  })

  it('can be finished early, only once', () => {
    const { result, clear } = setup(false)
    act(() => result.current.start())
    act(() => result.current.finish())
    act(() => vi.advanceTimersByTime(5000))
    expect(clear).toHaveBeenCalledTimes(1)
  })

  it('drops the restored phase after the animation', () => {
    const { result } = setup(false)
    act(() => result.current.restore())
    expect(result.current.phase).toBe('restored')
    act(() => vi.advanceTimersByTime(1000))
    expect(result.current.phase).toBe('idle')
  })
})
