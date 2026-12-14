import { useRef, useState, type PointerEvent } from 'react'

import { isMobile } from '@/lib/useIsMobile'

import { settleStage } from './sheetDrag'

/** 移動超過這個距離才算拖曳，不然當成點一下 */
const DRAG_START_PX = 6

interface Drag {
  startY: number
  startHeight: number
  moved: boolean
}

/** 手機底部面板的拖曳：拖曳中高度跟著手指，放手後停在半高、全高或關閉。 */
export function useSheetDrag(onClose: () => void) {
  const panelRef = useRef<HTMLDivElement>(null)
  const drag = useRef<Drag | null>(null)
  const wasDragged = useRef(false)
  const [stage, setStage] = useState<'half' | 'full'>('half')
  const [height, setHeight] = useState<number | null>(null)

  const onPointerDown = (event: PointerEvent<HTMLElement>) => {
    const button = (event.target as Element).closest('button')
    if (!isMobile() || (button && !button.hasAttribute('data-sheet-handle'))) return
    wasDragged.current = false
    const startHeight = panelRef.current?.offsetHeight ?? 0
    drag.current = { startY: event.clientY, startHeight, moved: false }
  }
  const onPointerMove = (event: PointerEvent<HTMLElement>) => {
    const current = drag.current
    if (!current) return
    const deltaY = event.clientY - current.startY
    if (!current.moved && Math.abs(deltaY) < DRAG_START_PX) return
    if (!current.moved) {
      event.currentTarget.setPointerCapture?.(event.pointerId)
      drag.current = { ...current, moved: true }
      wasDragged.current = true
    }
    setHeight(Math.max(0, current.startHeight - deltaY))
  }
  const finish = (deltaY: number) => {
    const moved = drag.current?.moved
    drag.current = null
    if (!moved) return
    const next = settleStage(stage, deltaY, window.innerHeight)
    if (next === 'closed') {
      onClose() // 高度留著，從手指放開的地方滑出去
      return
    }
    setHeight(null)
    setStage(next)
  }
  const onPointerUp = (event: PointerEvent<HTMLElement>) =>
    finish(event.clientY - (drag.current?.startY ?? event.clientY))

  return {
    panelRef,
    stage,
    dragging: height !== null,
    style: height === null ? undefined : { height },
    reset: () => {
      setHeight(null)
      setStage('half')
    },
    toggle: () => {
      if (wasDragged.current) {
        wasDragged.current = false // 拖曳放手後瀏覽器補送的 click 不算
        return
      }
      setStage(stage === 'half' ? 'full' : 'half')
    },
    zoneProps: { onPointerDown, onPointerMove, onPointerUp, onPointerCancel: () => finish(0) },
  }
}
