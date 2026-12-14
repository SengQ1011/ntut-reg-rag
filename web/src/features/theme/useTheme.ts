import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'

import { prefersReducedMotion } from '@/lib/motion'

import { applyTheme, resolveTheme, storeTheme, type Theme } from './theme'

const REVEAL_MS = 700
const FADE_CLASS = 'theme-fade'

/** 從按鈕中心畫圓擴散到視窗最遠的角落。 */
function reveal(origin: DOMRect): void {
  const x = origin.left + origin.width / 2
  const y = origin.top + origin.height / 2
  const radius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y))
  document.documentElement.animate(
    { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
    {
      duration: REVEAL_MS,
      easing: 'cubic-bezier(0.65,0,0.35,1)',
      pseudoElement: '::view-transition-new(root)',
    },
  )
}

/** turns：轉輪累計轉了幾格（一格 -90°）。偶數是太陽（淺色），奇數是月亮（深色）。 */
export function useTheme() {
  const [turns, setTurns] = useState(() => (resolveTheme() === 'dark' ? 1 : 0))
  const fadeTimer = useRef<number | undefined>(undefined)
  const theme: Theme = turns % 2 === 1 ? 'dark' : 'light'

  useLayoutEffect(() => applyTheme(theme), [theme])
  useEffect(() => () => window.clearTimeout(fadeTimer.current), [])

  const toggle = useCallback(
    (button: HTMLElement) => {
      storeTheme(theme === 'dark' ? 'light' : 'dark')
      const next = () => setTurns((count) => count + 1)
      if (prefersReducedMotion()) {
        next()
        return
      }
      if (document.startViewTransition) {
        const transition = document.startViewTransition(() => flushSync(next))
        // 連點時前一次轉場會被跳過，ready 會 reject；顏色已經換好，不用處理
        transition.ready.then(() => reveal(button.getBoundingClientRect())).catch(() => undefined)
        return
      }
      const root = document.documentElement
      window.clearTimeout(fadeTimer.current)
      root.classList.add(FADE_CLASS)
      next()
      fadeTimer.current = window.setTimeout(() => root.classList.remove(FADE_CLASS), REVEAL_MS)
    },
    [theme],
  )

  return { dark: theme === 'dark', wheelTurns: turns, toggle }
}
