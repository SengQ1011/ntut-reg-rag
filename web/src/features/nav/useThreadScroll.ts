import { useCallback, useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react'

import type { Turn } from '@/features/history/historyState'
import { prefersReducedMotion } from '@/lib/motion'

import { activeTurnIndex, isAtBottom } from './activeTurn'

/** 平滑捲動期間不重算目前題，避免跳來跳去 */
const JUMP_MS = 700
/** 停止捲動多久後，窄畫面的題目導覽淡出 */
const RAIL_IDLE_MS = 1800
/** 跳題時題目上緣和可視範圍上緣的距離 */
const JUMP_OFFSET_PX = 16
/** 自動對齊最新一題時，避開對話區上緣 56px 的淡出，提問才不會變淡 */
const REVEAL_OFFSET_PX = 56

const turnNodes = (scroller: HTMLElement) => [
  ...scroller.querySelectorAll<HTMLElement>('[data-turn]'),
]

/** 對話區的捲動：目前題、跳題、送出後捲到底、題目導覽要不要顯示。 */
export function useThreadScroll(scrollerRef: RefObject<HTMLElement | null>, turns: Turn[]) {
  const [active, setActive] = useState(0)
  const [scrolling, setScrolling] = useState(false)
  const jumpUntil = useRef(0)
  const idleTimer = useRef<number | undefined>(undefined)
  const atBottom = useRef(true)
  const lastId = turns.at(-1)?.id
  const lastPhase = turns.at(-1)?.state.phase
  const lastIndex = Math.max(0, turns.length - 1)

  const poke = useCallback(() => {
    window.clearTimeout(idleTimer.current)
    setScrolling(true)
    idleTimer.current = window.setTimeout(() => setScrolling(false), RAIL_IDLE_MS)
  }, [])
  useEffect(() => () => window.clearTimeout(idleTimer.current), [])

  // 進頁面、送出新問題、復原後：最後一題換了就捲到最底（清空則回到頂端）
  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    scroller.scrollTop = lastId ? scroller.scrollHeight : 0
    atBottom.current = true
    jumpUntil.current = 0
    setActive(lastIndex)
  }, [scrollerRef, lastId, lastIndex])

  // 最新一題的卡片長高（例如回答出來）：原本在最底就讓它從題目開始讀；使用者捲走了就不動
  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller || !atBottom.current || !lastPhase) return
    const top = turnNodes(scroller).at(-1)?.offsetTop ?? 0
    scroller.scrollTop = Math.max(0, top - REVEAL_OFFSET_PX)
  }, [scrollerRef, lastPhase])

  const onScroll = useCallback(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    poke()
    const { scrollTop, clientHeight, scrollHeight } = scroller
    atBottom.current = isAtBottom({ scrollTop, clientHeight, scrollHeight })
    if (Date.now() < jumpUntil.current) return
    const tops = turnNodes(scroller).map((node) => node.offsetTop)
    setActive(activeTurnIndex({ tops, scrollTop, clientHeight, scrollHeight }))
  }, [scrollerRef, poke])

  const jump = useCallback(
    (index: number) => {
      const scroller = scrollerRef.current
      const node = scroller && turnNodes(scroller)[index]
      if (!node) return
      jumpUntil.current = Date.now() + JUMP_MS
      scroller.scrollTo({
        top: Math.max(0, node.offsetTop - JUMP_OFFSET_PX),
        behavior: prefersReducedMotion() ? 'auto' : 'smooth',
      })
      setActive(index)
      poke()
    },
    [scrollerRef, poke],
  )

  return { active: Math.min(active, lastIndex), scrolling, onScroll, jump }
}
