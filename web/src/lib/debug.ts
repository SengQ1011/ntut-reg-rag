/**
 * 網址帶 ?debug 時顯示開發用資訊（k 值、檢索分數、模型與 request ID），給開發、評估、DEMO 用。
 * 一般使用者看不到這些，也不影響後端行為。
 */
export function isDebug(search: string): boolean {
  return new URLSearchParams(search).has('debug')
}
