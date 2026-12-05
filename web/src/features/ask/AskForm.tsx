import { useState, type FormEvent, type KeyboardEvent } from 'react'

import { Button } from '@/components/ui/button'
import { ASK_LIMITS } from '@/api/types'

interface AskFormProps {
  onAsk: (query: string, k: number) => void
  /** 顯示 k 值欄位（debug 模式）；不顯示時一律用預設 k */
  showK?: boolean
}

/** 問題輸入框。Enter 送出、Shift+Enter 換行；空白或超過字數不能送。送出後清空，重問同一題用結果區的重試。 */
export function AskForm({ onAsk, showK = false }: AskFormProps) {
  const [query, setQuery] = useState('')
  const [k, setK] = useState<number>(ASK_LIMITS.defaultK)
  const trimmed = query.trim()
  const canSubmit = trimmed.length > 0 && query.length <= ASK_LIMITS.maxQueryChars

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
    <form onSubmit={onSubmit} className="flex flex-col gap-2 rounded-xl border bg-card p-3">
      <label htmlFor="ask-query" className="sr-only">
        輸入你的校規問題
      </label>
      <textarea
        id="ask-query"
        rows={2}
        value={query}
        maxLength={ASK_LIMITS.maxQueryChars}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={onKeyDown}
        placeholder="輸入你的校規問題，例如「休學最多可以休幾年？」"
        className="resize-none bg-transparent text-base outline-none"
      />
      <div className="flex items-center gap-3 text-sm text-muted-foreground">
        {showK && (
          <label className="flex items-center gap-1">
            k
            <input
              type="number"
              min={ASK_LIMITS.minK}
              max={ASK_LIMITS.maxK}
              value={k}
              onChange={(event) => setK(Number(event.target.value))}
              className="w-14 rounded border px-1"
            />
          </label>
        )}
        <span className="ml-auto">
          {query.length} / {ASK_LIMITS.maxQueryChars}
        </span>
        <Button type="submit" disabled={!canSubmit}>
          送出
        </Button>
      </div>
    </form>
  )
}
