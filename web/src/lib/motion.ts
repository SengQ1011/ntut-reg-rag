/** 作業系統是否開了「減少動態效果」。CSS 那邊另外寫 @media，這裡給 JS 控制的動畫用。 */
export function prefersReducedMotion(): boolean {
  return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
}
