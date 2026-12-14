import { CircleAlert, RotateCw } from 'lucide-react'

import type { ApiError } from '@/api/client'
import type { RetrievalResult } from '@/api/types'

import { CitationRow } from './CitationRow'
import { DebugPanel } from './DebugPanel'

interface ErrorCardProps {
  error: ApiError
  retrieval: RetrievalResult | null
  /** 不能重試時不給 */
  onRetry?: () => void
  debug?: boolean
}

export function ErrorCard({ error, retrieval, onRetry, debug = false }: ErrorCardProps) {
  const hits = retrieval?.hits ?? []
  return (
    <article className="flex flex-col overflow-hidden rounded-[16px_16px_16px_4px] border border-(--border-danger) bg-(--bg-surface)">
      <div
        role="alert"
        className="flex flex-wrap items-start gap-3.5 border-b border-(--border-danger-soft) bg-(--bg-danger-soft) px-8 py-[22px] last:border-b-0 mobile:px-[18px]"
      >
        <span className="flex shrink-0 pt-0.5 text-(--fg-danger)">
          <CircleAlert size={22} aria-hidden="true" />
        </span>
        <div className="flex min-w-0 flex-[999_1_340px] flex-col gap-1.5 mobile:flex-[999_1_200px]">
          <span className="text-[17px] font-bold">回答沒有產生成功</span>
          <p className="text-[15px] leading-[1.8] text-(--fg-body)">{error.detail}</p>
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="focusable flex min-h-11 shrink-0 items-center gap-2 self-center rounded-[10px] border border-(--border-control) bg-(--bg-surface) px-4 text-[15px] font-semibold text-(--fg-accent) hover:border-(--border-accent) hover:bg-(--bg-accent-soft)"
          >
            <RotateCw size={16} aria-hidden="true" />
            重試
          </button>
        )}
      </div>
      {(hits.length > 0 || error.requestId) && (
        <div className="flex flex-col gap-1 px-8 pt-5 pb-6 mobile:px-[18px]">
          {hits.length > 0 && (
            <>
              <div className="flex flex-wrap items-baseline gap-2.5">
                <span className="text-[13px] font-bold tracking-[0.08em] text-(--fg-muted)">
                  已找到的條文
                </span>
                <span className="text-[13px] text-(--fg-muted)">
                  檢索有完成，可以先看這 {hits.length} 條
                </span>
              </div>
              <div>
                {hits.map((hit) => (
                  <CitationRow key={hit.chunk_id} chunk={hit.chunk} />
                ))}
              </div>
            </>
          )}
          {debug && retrieval && <DebugPanel retrieval={retrieval} />}
          {error.requestId && (
            <span className="pt-2.5 text-xs break-all text-(--fg-muted)">
              回報問題時請附上 ID：{error.requestId}
            </span>
          )}
        </div>
      )}
    </article>
  )
}
