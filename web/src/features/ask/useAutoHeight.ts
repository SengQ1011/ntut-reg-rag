import { useLayoutEffect, type RefObject } from 'react'

/** 高度跟著文字長：內容、提示文字、寬度或字型改變都重算；超過上限才改成框內捲動。 */
export function useAutoHeight(
  ref: RefObject<HTMLTextAreaElement | null>,
  maxHeightPx: number,
  value: string,
  placeholder: string,
) {
  useLayoutEffect(() => {
    if (ref.current) fit(ref.current, maxHeightPx)
  }, [ref, maxHeightPx, value, placeholder])

  useLayoutEffect(() => {
    const input = ref.current
    if (!input) return
    const refit = () => fit(input, maxHeightPx)
    let width = input.offsetWidth
    const observer = new ResizeObserver(() => {
      if (input.offsetWidth === width) return // 自己改高度也會觸發，只看寬度
      width = input.offsetWidth
      refit()
    })
    observer.observe(input)
    const fonts = document.fonts as FontFaceSet | undefined
    fonts?.addEventListener('loadingdone', refit)
    return () => {
      observer.disconnect()
      fonts?.removeEventListener('loadingdone', refit)
    }
  }, [ref, maxHeightPx])
}

function fit(input: HTMLTextAreaElement, maxHeightPx: number) {
  input.style.height = 'auto'
  const content = input.scrollHeight
  input.style.height = `${Math.min(content, maxHeightPx)}px`
  input.style.overflowY = content > maxHeightPx ? 'auto' : 'hidden'
}
