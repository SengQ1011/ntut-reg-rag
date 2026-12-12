import { useEffect, useRef, useState } from 'react'
import { Trash2 } from 'lucide-react'

import { ASK_LIMITS } from '@/api/types'
import { Header } from '@/components/Header'
import { Toast, UndoToast } from '@/components/Toast'
import { useToast } from '@/components/useToast'
import { AskForm } from '@/features/ask/AskForm'
import { canChoose, canRechoose, canRetry } from '@/features/history/historyState'
import { useClearAnimation } from '@/features/history/useClearAnimation'
import { useHistory } from '@/features/history/useHistory'
import { Hero } from '@/features/home/Hero'
import { JumpPill } from '@/features/nav/JumpPill'
import { QuestionRail } from '@/features/nav/QuestionRail'
import { useThreadScroll } from '@/features/nav/useThreadScroll'
import { ProgramSelect } from '@/features/program/ProgramSelect'
import { FETCHED_DATE, REGULATIONS } from '@/features/regulations/regulations'
import { RegulationsDrawer } from '@/features/regulations/RegulationsDrawer'
import { ThreadTurn } from '@/features/thread/ThreadTurn'
import { useIsMobile } from '@/lib/useIsMobile'
import { cn } from '@/lib/utils'

const PLACEHOLDER_EMPTY = '問校規，例如「學生申請雙主修需要符合哪些條件？」'
/** 手機寬度放得下一行的版本 */
const PLACEHOLDER_EMPTY_MOBILE = '問校規，例如「怎麼申請雙主修？」'
const PLACEHOLDER_NEXT = '新問題請寫完整，我不會記得上一題'

/** debug：顯示 k 值、檢索分數、模型與 request ID 等開發用資訊（見 lib/debug.ts） */
export default function App({ debug = false }: { debug?: boolean }) {
  const history = useHistory()
  const { turns, expandedTurnId, busy, canUndo, ask, retry, clear, undo } = history
  const { choose, rechoose, cancelRechoose, defaultProgram, setDefaultProgram } = history
  const toast = useToast()
  const [docsOpener, setDocsOpener] = useState<HTMLElement | null>(null)
  const scrollerRef = useRef<HTMLDivElement>(null)
  const scroll = useThreadScroll(scrollerRef, turns)
  const clearing = useClearAnimation(scrollerRef, clear, turns.length)
  const questions = turns.map((turn) => turn.query)
  const nav = { questions, active: scroll.active, onJump: scroll.jump }
  const hasNav = turns.length > 1

  const { hide } = toast
  useEffect(() => {
    if (canUndo) hide() // 和復原膠囊同一個位置，不要疊在一起
  }, [canUndo, hide])

  const onAsk = (query: string, k: number) => {
    // 還在掉落就送出新問題：視同清除已生效
    if (clearing.phase === 'falling') clearing.finish()
    ask(query, k)
  }
  const onClear = () => {
    if (!busy && turns.length > 0 && clearing.phase !== 'falling') clearing.start()
  }
  const onUndo = () => {
    clearing.restore()
    undo()
  }

  const emptyPlaceholder = useIsMobile() ? PLACEHOLDER_EMPTY_MOBILE : PLACEHOLDER_EMPTY

  return (
    <div
      className={cn(
        'relative flex h-dvh flex-col overflow-hidden bg-(--bg-page)',
        clearing.phase !== 'idle' && clearing.phase,
      )}
    >
      <Header>
        <ProgramSelect value={defaultProgram} onChange={setDefaultProgram} />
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
      <div ref={scrollerRef} onScroll={scroll.onScroll} className="chat-scroller">
        <main className="mx-auto flex w-full max-w-[880px] flex-col gap-12 px-8 pt-12 pb-[156px] mobile:gap-10 mobile:px-3.5 mobile:pt-5 mobile:pb-[168px]">
          {turns.length === 0 ? (
            <Hero onAsk={(query) => onAsk(query, ASK_LIMITS.defaultK)} />
          ) : (
            turns.map((turn, index) => (
              <ThreadTurn
                key={turn.id}
                turn={turn}
                index={index}
                expandFirst={turn.id === expandedTurnId}
                onRetry={canRetry(turns, turn.id) ? () => retry(turn.id) : undefined}
                onChoose={
                  canChoose(turns, turn.id) ? (program) => choose(turn.id, program) : undefined
                }
                onRechoose={canRechoose(turns, turn.id) ? () => rechoose(turn.id) : undefined}
                onCancelRechoose={
                  turn.previous && canChoose(turns, turn.id)
                    ? () => cancelRechoose(turn.id)
                    : undefined
                }
                onToast={toast.show}
                onShowRegulations={setDocsOpener}
                debug={debug}
              />
            ))
          )}
        </main>
      </div>
      {hasNav && <QuestionRail {...nav} scrolling={scroll.scrolling} />}
      <footer className="composer-dock pointer-events-none absolute inset-x-0 bottom-0 pt-7 pb-2.5">
        <div className="pointer-events-auto mx-auto flex max-w-[880px] flex-col gap-2 px-8 mobile:px-3">
          <div
            className={cn(
              'composer-flip',
              hasNav && scroll.active < turns.length - 1 && 'navigating',
            )}
          >
            <AskForm
              onAsk={onAsk}
              placeholder={turns.length === 0 ? emptyPlaceholder : PLACEHOLDER_NEXT}
              showK={debug}
            />
            {hasNav && <JumpPill {...nav} />}
          </div>
          <p className="text-center text-xs text-(--fg-muted)">
            回答由 AI 產生，僅供參考，請以原文條文為準。
          </p>
        </div>
      </footer>
      <Toast on={toast.on}>{toast.text}</Toast>
      <UndoToast on={canUndo} onUndo={onUndo} />
      <RegulationsDrawer
        regulations={REGULATIONS}
        fetchedDate={FETCHED_DATE}
        opener={docsOpener}
        onClose={() => setDocsOpener(null)}
      />
    </div>
  )
}
