// 讓 expect 多出 toBeInTheDocument 等 DOM matcher
import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'

// 沒開 vitest globals，Testing Library 不會自己宣告 act 環境、也不會在每個測試後清掉畫面
;(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
afterEach(() => {
  cleanup()
})
