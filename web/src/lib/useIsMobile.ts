import { useSyncExternalStore } from 'react'

/** 和 index.css 的 mobile variant 同一個寬度 */
const MOBILE_QUERY = '(max-width: 760px)'

export const isMobile = () => window.matchMedia(MOBILE_QUERY).matches

function subscribe(onChange: () => void) {
  const media = window.matchMedia(MOBILE_QUERY)
  media.addEventListener('change', onChange)
  return () => media.removeEventListener('change', onChange)
}

/** 目前是不是手機寬度，視窗改變時會更新。只給 CSS 做不到的地方用（例如提示文字）。 */
export function useIsMobile(): boolean {
  return useSyncExternalStore(subscribe, isMobile)
}
