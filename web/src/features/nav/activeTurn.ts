export interface ScrollMetrics {
  /** 每一題上緣在捲動內容裡的位置 */
  tops: number[]
  scrollTop: number
  clientHeight: number
  scrollHeight: number
}

/** 差幾 px 內都算捲到底 */
const BOTTOM_SLACK_PX = 4
/** 題目上緣進到可視範圍上方這個比例內，就算讀到這一題 */
const READING_LINE = 0.35

export function isAtBottom({
  scrollTop,
  clientHeight,
  scrollHeight,
}: Omit<ScrollMetrics, 'tops'>): boolean {
  return scrollTop + clientHeight >= scrollHeight - BOTTOM_SLACK_PX
}

/** 目前所在題（從 0 開始）；沒有題目時是 0。 */
export function activeTurnIndex(metrics: ScrollMetrics): number {
  const { tops, scrollTop, clientHeight } = metrics
  const last = Math.max(0, tops.length - 1)
  if (isAtBottom(metrics)) return last
  const passed = tops.filter((top) => top - scrollTop <= clientHeight * READING_LINE)
  return Math.max(0, passed.length - 1)
}
