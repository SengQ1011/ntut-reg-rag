export type SheetStage = 'half' | 'full' | 'closed'

/** 拉超過這個距離才換段，避免手抖 */
const SNAP_PX = 48
/** 全高時往下拉超過畫面的這個比例，直接關閉 */
const CLOSE_RATIO = 0.45

/** 放手後停在哪一段。deltaY 往下為正。 */
export function settleStage(
  from: 'half' | 'full',
  deltaY: number,
  viewportHeight: number,
): SheetStage {
  if (deltaY <= -SNAP_PX) return 'full'
  if (deltaY < SNAP_PX) return from
  if (from === 'half') return 'closed'
  return deltaY > viewportHeight * CLOSE_RATIO ? 'closed' : 'half'
}
