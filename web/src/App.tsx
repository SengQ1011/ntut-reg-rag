import { useEffect, useLayoutEffect, useRef } from 'react'
import { Trash2 } from 'lucide-react'

import { ASK_LIMITS } from '@/api/types'
import { Header } from '@/components/Header'
import { Toast, UndoToast } from '@/components/Toast'
import { useToast } from '@/components/useToast'
import { AskForm } from '@/features/ask/AskForm'
import { canRetry } from '@/features/history/historyState'
import { useHistory } from '@/features/history/useHistory'
import { Hero } from '@/features/home/Hero'
import { ThreadTurn } from '@/features/thread/ThreadTurn'

const PLACEHOLDER_EMPTY = '問校規，例如「學生申請雙主修需要符合哪些條件？」'
const PLACEHOLDER_NEXT = '新問題請寫完整，我不會記得上一題'

/** debug：顯示 k 值、檢索分數、模型與 request ID 等開發用資訊（見 lib/debug.ts） */
export default function App({ debug = false }: { debug?: boolean }) {
  const { turns, expandedTurnId, busy, canUndo, ask, retry, clear, undo } = useHistory()
  const toast = useToast()
  const scrollerRef = useRef<HTMLDivElement>(null)
  const lastId = turns.at(-1)?.id

  // 進頁面、送出新問題、復原後都捲到最底
  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (scroller) scroller.scrollTop = lastId ? scroller.scrollHeight : 0
  }, [lastId])

  const { hide } = toast
  useEffect(() => {
    if (canUndo) hide() // 和復原膠囊同一個位置，不要疊在一起
  }, [canUndo, hide])

  const onClear = () => {
    if (!busy) clear()
  }

  return (
    <div className="relative flex h-dvh flex-col overflow-hidden bg-(--bg-page)">
      <Header>
        <button
          type="button"
          aria-disabled={busy}
          title={busy ? '回答產生中，完成後才能清除' : undefined}
          aria-label={busy ? '清除紀錄（回答產生中，暫時不能用）' : '清除紀錄'}
          onClick={onClear}
          className="icon-btn focusable w-auto gap-2 px-3.5 text-sm aria-disabled:cursor-not-allowed! aria-disabled:opacity-45 mobile:w-11 mobile:px-0"
        >
          <Trash2 size={18} aria-hidden="true" />
          <span className="mobile:hidden">清除紀錄</span>
        </button>
      </Header>
      <div ref={scrollerRef} className="chat-scroller">
        <main className="mx-auto flex w-full max-w-[880px] flex-col gap-12 px-8 pt-12 pb-[156px] mobile:gap-10 mobile:px-3.5 mobile:pt-5 mobile:pb-[168px]">
          {turns.length === 0 ? (
            <Hero onAsk={(query) => ask(query, ASK_LIMITS.defaultK)} />
          ) : (
            turns.map((turn, index) => (
              <ThreadTurn
                key={turn.id}
                turn={turn}
                index={index}
                expandFirst={turn.id === expandedTurnId}
                onRetry={canRetry(turns, turn.id) ? () => retry(turn.id) : undefined}
                onToast={toast.show}
                debug={debug}
              />
            ))
          )}
        </main>
      </div>
      <footer className="composer-dock pointer-events-none absolute inset-x-0 bottom-0 pt-7 pb-2.5">
        <div className="pointer-events-auto mx-auto flex max-w-[880px] flex-col gap-2 px-8 mobile:px-3">
          <AskForm
            onAsk={ask}
            placeholder={turns.length === 0 ? PLACEHOLDER_EMPTY : PLACEHOLDER_NEXT}
            showK={debug}
          />
          <p className="text-center text-xs text-(--fg-muted)">
            回答由 AI 產生，僅供參考，請以原文條文為準。
          </p>
        </div>
      </footer>
      <Toast on={toast.on}>{toast.text}</Toast>
      <UndoToast on={canUndo} onUndo={undo} />
    </div>
  )
}
