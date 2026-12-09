import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useToast } from './useToast'

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

const wait = (ms: number) => act(() => vi.advanceTimersByTime(ms))

describe('useToast', () => {
  it('shows the text, then turns off by itself', () => {
    const { result } = renderHook(() => useToast())
    act(() => result.current.show('已複製'))
    expect(result.current).toMatchObject({ on: true, text: '已複製' })

    wait(1800)

    expect(result.current.on).toBe(false)
  })

  it('a new toast replaces the old one and restarts the timer', () => {
    const { result } = renderHook(() => useToast())
    act(() => result.current.show('第一則'))
    wait(1000)
    act(() => result.current.show('第二則'))
    wait(1000)

    expect(result.current).toMatchObject({ on: true, text: '第二則' })
  })

  it('hide turns it off at once', () => {
    const { result } = renderHook(() => useToast())
    act(() => result.current.show('已複製'))
    act(() => result.current.hide())

    expect(result.current.on).toBe(false)
    expect(vi.getTimerCount()).toBe(0)
  })
})
