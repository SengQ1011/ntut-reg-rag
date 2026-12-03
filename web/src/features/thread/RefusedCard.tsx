import { SearchX } from 'lucide-react'

import type { Answer } from '@/api/types'

import { DebugPanel } from './DebugPanel'
import { debugSummary } from './debugSummary'
import { HitGroup } from './HitGroup'

interface RefusedCardProps {
  answer: Answer
  requestId: string
  /** 參數是被點的按鈕，關閉清單時焦點要回到它 */
  onShowRegulations?: (opener: HTMLElement) => void
  debug?: boolean
}

/** 拒答：說明查無規定、收錄的法規入口、檢索到的條文。 */
export function RefusedCard({
  answer,
  requestId,
  onShowRegulations,
  debug = false,
}: RefusedCardProps) {
  const { hits } = answer.retrieval
  return (
    <article className="answer-card">
      <div className="flex items-start gap-3.5">
        <span className="flex shrink-0 pt-[3px] text-(--fg-muted)">
          <SearchX size={22} aria-hidden="true" />
        </span>
        <div className="flex min-w-0 flex-col gap-1.5">
          <span className="text-lg font-bold">校規中查無相關規定</span>
          <p className="answer-text">{answer.answer}</p>
          {onShowRegulations && (
            <p className="flex flex-wrap items-center gap-1 text-sm text-(--fg-muted)">
              想確認這題在不在範圍內？
              <button
                type="button"
                aria-haspopup="dialog"
                onClick={(event) => onShowRegulations(event.currentTarget)}
                className="focusable min-h-11 px-1 text-(--fg-accent) underline hover:text-(--fg-accent-hover)"
              >
                查看收錄的法規
              </button>
            </p>
          )}
        </div>
      </div>
      {debug && (
        <DebugPanel retrieval={answer.retrieval} summary={debugSummary(answer, requestId)} />
      )}
      <HitGroup title="檢索到的條文" note={`${hits.length} 條・模型判斷無法據此回答`} hits={hits} />
    </article>
  )
}
