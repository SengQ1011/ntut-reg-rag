import { useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { ArrowUp } from 'lucide-react'

import { ASK_LIMITS } from '@/api/types'
import { cn } from '@/lib/utils'

const MAX_HEIGHT_PX = 200

interface AskFormProps {
  onAsk: (query: string, k: number) => void
  placeholder: string
  /** 顯示 k 值欄位（debug 模式）；不顯示時一律用預設 k */
  showK?: boolean
  className?: string
}

/** 輸入膠囊。Enter 送出、Shift+Enter 換行；空白或超過字數不能送。送出後清空，重問同一題用錯誤卡片的重試。 */
export function AskForm({ onAsk, placeholder, showK = false, className }: AskFormProps) {
  const [query, setQuery] = useState('')
  const [k, setK] = useState<number>(ASK_LIMITS.defaultK)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const trimmed = query.trim()
  const canSubmit = trimmed.length > 0 && query.length <= ASK_LIMITS.maxQueryChars

  // 高度跟著內容長，超過上限改成框內捲動
  useLayoutEffect(() => {
    const input = inputRef.current
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, MAX_HEIGHT_PX)}px`
  }, [query])

  const submit = () => {
    if (!canSubmit) return
    onAsk(trimmed, k)
    setQuery('')
  }
  const onSubmit = (event: FormEvent) => {
    event.preventDefault()
    submit()
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault() // 中文輸入法選字時按 Enter 不送出
      submit()
    }
  }

  return (
    <form
      onSubmit={onSubmit}
      className={cn('composer flex items-end gap-1 py-1.5 pr-1.5 pl-2', className)}
    >
      <label htmlFor="ask-query" className="sr-only">
        輸入你的校規問題
      </label>
      <textarea
        ref={inputRef}
        id="ask-query"
        rows={1}
        value={query}
        maxLength={ASK_LIMITS.maxQueryChars}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={onKeyDown}
        placeholder={placeholder}
        className="max-h-[200px] min-w-0 flex-auto resize-none overflow-y-auto bg-transparent px-3 py-2.5 text-base leading-normal outline-none placeholder:text-(--fg-muted)"
      />
      {showK && (
        <label className="flex h-11 items-center gap-1 text-sm text-(--fg-muted)">
          k
          <input
            type="number"
            min={ASK_LIMITS.minK}
            max={ASK_LIMITS.maxK}
            value={k}
            onChange={(event) => setK(Number(event.target.value))}
            className="w-14 rounded border border-(--border-control) bg-transparent px-1"
          />
        </label>
      )}
      <button
        type="submit"
        aria-label="送出"
        disabled={!canSubmit}
        className="focusable flex size-11 shrink-0 items-center justify-center rounded-full bg-(--bg-accent) text-(--fg-on-accent) disabled:bg-(--bg-control-off) disabled:text-(--fg-muted)"
      >
        <ArrowUp size={18} strokeWidth={2.5} aria-hidden="true" />
      </button>
    </form>
  )
}
