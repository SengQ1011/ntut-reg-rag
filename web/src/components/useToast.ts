import { useCallback, useEffect, useRef, useState } from 'react'

const SHOW_MS = 1800

/** 同時只有一個 toast；新的直接換掉舊的。 */
export function useToast() {
  const [text, setText] = useState('')
  const [on, setOn] = useState(false)
  const timer = useRef<number | undefined>(undefined)

  const show = useCallback((next: string) => {
    window.clearTimeout(timer.current)
    setText(next)
    setOn(true)
    timer.current = window.setTimeout(() => setOn(false), SHOW_MS)
  }, [])
  const hide = useCallback(() => {
    window.clearTimeout(timer.current)
    setOn(false)
  }, [])
  useEffect(() => () => window.clearTimeout(timer.current), [])

  return { text, on, show, hide }
}
