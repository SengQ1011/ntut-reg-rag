import { useCallback, useEffect, useRef, useState, type RefObject } from 'react'

import { prefersReducedMotion } from '@/lib/motion'

/** falling：卡片正在掉落；restored：復原後正在浮回 */
export type ClearPhase = 'idle' | 'falling' | 'restored'

const STAGGER_S = 0.07
const ROTATE_EVEN = '7deg'
const ROTATE_ODD = '-5deg'
/** 最後一塊掉完到切換首頁的間隔 */
const SWITCH_DELAY_MS = 120
/** 一直沒收到 animationend 的保險 */
const FALLBACK_MS = 3000
/** 浮回動畫播完後拿掉 class，之後的新題才不會跟著播 */
const RESTORED_BASE_MS = 600
const RESTORED_STEP_MS = 60

/** 排好掉落順序（最下面那塊先掉），回傳最後掉的那塊；畫面上沒有卡片時回傳 undefined。 */
function prepareFall(scroller: HTMLElement): HTMLElement | undefined {
  const box = scroller.getBoundingClientRect()
  const cards = [...scroller.querySelectorAll<HTMLElement>('main section > *')]
  const isVisible = (card: HTMLElement) => {
    const rect = card.getBoundingClientRect()
    return rect.bottom > box.top && rect.top < box.bottom
  }
  // 展開的條文自己寫了 visibility: visible，所以畫面外的用 opacity 藏
  for (const card of cards.filter((item) => !isVisible(item))) {
    card.style.animation = 'none'
    card.style.opacity = '0'
  }
  const falling = cards.filter(isVisible).reverse()
  falling.forEach((card, index) => {
    card.style.animationDelay = `${index * STAGGER_S}s`
    card.style.setProperty('--fall-rotate', index % 2 === 0 ? ROTATE_EVEN : ROTATE_ODD)
  })
  return falling.at(-1)
}

/** 清除紀錄的掉落動畫。clear 在動畫播完才呼叫；減少動態效果時立刻呼叫。 */
export function useClearAnimation(
  scrollerRef: RefObject<HTMLElement | null>,
  clear: () => void,
  turnCount: number,
) {
  const [phase, setPhase] = useState<ClearPhase>('idle')
  const timer = useRef<number | undefined>(undefined)

  useEffect(() => () => window.clearTimeout(timer.current), [])

  const finish = useCallback(() => {
    window.clearTimeout(timer.current)
    setPhase('idle')
    clear()
  }, [clear])

  const start = useCallback(() => {
    const scroller = scrollerRef.current
    const last = !scroller || prefersReducedMotion() ? undefined : prepareFall(scroller)
    if (!last) {
      finish()
      return
    }
    setPhase('falling')
    const schedule = (ms: number) => {
      window.clearTimeout(timer.current)
      timer.current = window.setTimeout(finish, ms)
    }
    schedule(FALLBACK_MS)
    last.addEventListener('animationend', function onEnd(event) {
      // 卡片裡面的小動畫（例如骨架）也會冒泡上來，只認這塊自己的
      if (event.target !== last) return
      last.removeEventListener('animationend', onEnd)
      schedule(SWITCH_DELAY_MS)
    })
  }, [scrollerRef, finish])

  const restore = useCallback(() => {
    window.clearTimeout(timer.current)
    setPhase('restored')
  }, [])

  useEffect(() => {
    if (phase !== 'restored') return
    const done = window.setTimeout(
      () => setPhase('idle'),
      RESTORED_BASE_MS + turnCount * RESTORED_STEP_MS,
    )
    return () => window.clearTimeout(done)
  }, [phase, turnCount])

  return { phase, start, finish, restore }
}
