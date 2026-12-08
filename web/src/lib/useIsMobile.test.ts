import { act, renderHook } from '@testing-library/react'
import { expect, it } from 'vitest'

import { useIsMobile } from './useIsMobile'

it('follows the viewport width', () => {
  let matches = false
  let notify = () => {}
  window.matchMedia = () =>
    ({
      get matches() {
        return matches
      },
      addEventListener: (_: string, listener: () => void) => {
        notify = listener
      },
      removeEventListener: () => undefined,
    }) as unknown as MediaQueryList
  const { result } = renderHook(() => useIsMobile())
  expect(result.current).toBe(false)
  matches = true
  act(() => notify())
  expect(result.current).toBe(true)
})
