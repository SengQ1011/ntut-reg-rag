// 讓 expect 多出 toBeInTheDocument 等 DOM matcher
import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach } from 'vitest'

// 沒開 vitest globals，Testing Library 不會自己宣告 act 環境、也不會在每個測試後清掉畫面
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

// jsdom 也沒有 ResizeObserver
window.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
}

// jsdom 沒有 scrollIntoView
Element.prototype.scrollIntoView ??= () => {}

// jsdom 沒有 matchMedia。預設開「減少動態效果」、淺色，讓動畫直接跳過，測試不用等動畫
beforeEach(() => {
  window.matchMedia = (query: string) =>
    ({
      matches: query.includes('prefers-reduced-motion'),
      media: query,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    }) as unknown as MediaQueryList
})

afterEach(() => {
  cleanup()
  window.localStorage.clear()
  document.documentElement.className = ''
})
