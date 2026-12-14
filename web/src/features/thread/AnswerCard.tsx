import type { Answer } from '@/api/types'

import { CitationRow } from './CitationRow'
import { DebugPanel } from './DebugPanel'
import { debugSummary } from './debugSummary'
import { HitGroup } from './HitGroup'
import { SectionTitle } from './SectionTitle'

interface AnswerCardProps {
  answer: Answer
  requestId: string
  /** 第一條引用預設展開 */
  expandFirst: boolean
  debug?: boolean
}

/** 回答完成：回答文字、引用條文、其他相關條文。 */
export function AnswerCard({ answer, requestId, expandFirst, debug = false }: AnswerCardProps) {
  const { hits } = answer.retrieval
  const hitById = new Map(hits.map((hit) => [hit.chunk_id, hit]))
  const citedIds = new Set(answer.citations.map((citation) => citation.chunk_id))
  // 同一條可能被引用兩次，只列一次；檢索結果裡找不到的跳過
  const cited = [...citedIds].flatMap((id) => hitById.get(id) ?? [])
  const others = hits.filter((hit) => !citedIds.has(hit.chunk_id))
  return (
    <article className="answer-card">
      <p className="answer-text">{answer.answer}</p>
      {cited.length > 0 && (
        <div className="flex flex-col border-t border-(--border-section) pt-3.5">
          <SectionTitle>引用條文</SectionTitle>
          <div>
            {cited.map((hit, index) => (
              <CitationRow
                key={hit.chunk_id}
                chunk={hit.chunk}
                defaultOpen={expandFirst && index === 0}
              />
            ))}
          </div>
        </div>
      )}
      {debug && (
        <DebugPanel
          retrieval={answer.retrieval}
          citedIds={citedIds}
          summary={debugSummary(answer, requestId)}
        />
      )}
      <HitGroup title="其他相關條文" note={`${others.length} 條`} hits={others} />
    </article>
  )
}
