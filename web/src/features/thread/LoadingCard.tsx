import { Check } from 'lucide-react'

import type { RetrievalResult } from '@/api/types'

import { CitationRow } from './CitationRow'
import { DebugPanel } from './DebugPanel'
import { SectionTitle } from './SectionTitle'
import { useElapsedSeconds } from './useElapsedSeconds'

interface LoadingCardProps {
  startedAt: number
  /** null：還在檢索；有值：檢索完成、正在生成 */
  retrieval: RetrievalResult | null
  debug?: boolean
}

function Pulse() {
  return (
    <span className="flex size-[22px] shrink-0 items-center justify-center">
      <span className="dot-pulse size-3 rounded-full bg-(--bg-accent)" />
    </span>
  )
}

function Elapsed({ startedAt }: { startedAt: number }) {
  const seconds = useElapsedSeconds(startedAt)
  // 每秒都變，不要讓報讀軟體一直唸
  return (
    <span aria-live="off" className="text-[13px] text-(--fg-muted)">
      已等 {seconds} 秒
    </span>
  )
}

/** 生成中的卡片，兩段式：找條文 → 整理回答。 */
export function LoadingCard({ startedAt, retrieval, debug = false }: LoadingCardProps) {
  const row = 'flex items-center gap-3 text-base'
  return (
    <div role="status" aria-live="polite" aria-atomic="false">
      <article className="answer-card">
        <ol className="flex flex-col gap-3">
          {retrieval ? (
            <>
              <li className={row}>
                <span className="flex size-[22px] shrink-0 items-center justify-center rounded-full bg-(--bg-success-soft) text-(--fg-success)">
                  <Check size={14} strokeWidth={3} aria-hidden="true" />
                </span>
                <span>檢索完成，找到 {retrieval.hits.length} 條相關條文</span>
              </li>
              <li className={row}>
                <Pulse />
                <span>正在整理回答…</span>
                <Elapsed startedAt={startedAt} />
              </li>
            </>
          ) : (
            <li className={row}>
              <Pulse />
              <span>正在找相關條文…</span>
            </li>
          )}
        </ol>
        <div className="flex flex-col gap-2.5" aria-hidden="true">
          <div className="skeleton w-[92%]" />
          <div className="skeleton w-[78%]" />
          <div className="skeleton w-[55%]" />
        </div>
        {retrieval && (
          <p className="text-[13px] text-(--fg-muted)">模型在本機執行，通常需要 10 到 20 秒。</p>
        )}
        {retrieval && retrieval.hits.length > 0 && (
          <div className="flex flex-col border-t border-(--border-section) pt-3.5">
            <SectionTitle>先看找到的條文</SectionTitle>
            <div>
              {retrieval.hits.map((hit) => (
                <CitationRow key={hit.chunk_id} chunk={hit.chunk} />
              ))}
            </div>
          </div>
        )}
        {debug && retrieval && <DebugPanel retrieval={retrieval} />}
      </article>
    </div>
  )
}
