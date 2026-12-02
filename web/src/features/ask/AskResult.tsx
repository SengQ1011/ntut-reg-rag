import { Button } from '@/components/ui/button'
import type { Answer, Hit, RetrievalResult } from '@/api/types'
import { Feedback } from '@/features/feedback/Feedback'

import type { AskState } from './askState'

interface AskResultProps {
  state: AskState
  onRetry: () => void
  /** 顯示檢索分數、模型與 request ID 等開發用資訊 */
  debug?: boolean
}

const NO_CITATIONS = new Set<string>()

/**
 * 陽春版結果區（骨架用）：狀態、回答、引用、檢索結果、錯誤。
 * 正式的 A 方向設計會在之後換掉這裡的版面，但資料流不變。
 */
export function AskResult({ state, onRetry, debug = false }: AskResultProps) {
  if (state.phase === 'idle') return null
  return (
    <section aria-live="polite" className="flex flex-col gap-4">
      <p className="self-end rounded-2xl bg-primary px-4 py-2 text-primary-foreground">
        {state.query}
      </p>
      {state.phase === 'retrieving' && <Status text="① 檢索條文中…" />}
      {state.phase === 'generating' && (
        <>
          <Status text={`① 找到 ${state.retrieval.hits.length} 條 → ② 生成回答中…`} />
          <RetrievedHits
            retrieval={state.retrieval}
            citedIds={NO_CITATIONS}
            title="找到的相關條文"
            debug={debug}
            open
          />
        </>
      )}
      {state.phase === 'done' && (
        <AnswerView answer={state.answer} requestId={state.requestId} debug={debug} />
      )}
      {state.phase === 'error' && (
        <div role="alert" className="flex flex-col gap-2 rounded-xl border border-amber-500 p-4">
          <p>{state.error.detail}</p>
          {state.error.retryable && (
            <Button variant="outline" onClick={onRetry} className="self-start">
              用同一題重試
            </Button>
          )}
          {/* 錯誤時一般使用者也看得到 ID，回報問題時才找得到後端 log */}
          {state.error.requestId && (
            <p className="text-xs text-muted-foreground">回報用 ID：{state.error.requestId}</p>
          )}
          {state.retrieval && (
            <RetrievedHits
              retrieval={state.retrieval}
              citedIds={NO_CITATIONS}
              title="找到的相關條文"
              debug={debug}
            />
          )}
        </div>
      )}
    </section>
  )
}

function Status({ text }: { text: string }) {
  return <p className="text-sm text-muted-foreground">{text}</p>
}

function AnswerView({
  answer,
  requestId,
  debug,
}: {
  answer: Answer
  requestId: string
  debug: boolean
}) {
  const hitById = new Map(answer.retrieval.hits.map((hit) => [hit.chunk_id, hit]))
  const citedIds = new Set(answer.citations.map((citation) => citation.chunk_id))
  return (
    <article className="flex flex-col gap-3 rounded-xl border bg-card p-5">
      {answer.refused && <p className="font-bold">校規中查無相關規定</p>}
      <p className="leading-relaxed whitespace-pre-line">{answer.answer}</p>
      {answer.citations.length > 0 && (
        <div className="flex flex-col gap-2">
          <h2 className="text-sm font-bold text-muted-foreground">引用條文</h2>
          {answer.citations.map((citation) => {
            const hit = hitById.get(citation.chunk_id)
            return hit ? <ChunkDetails key={citation.chunk_id} hit={hit} /> : null
          })}
        </div>
      )}
      <RetrievedHits
        retrieval={answer.retrieval}
        citedIds={citedIds}
        title="其他相關條文"
        debug={debug}
      />
      {debug && (
        <p className="text-xs text-muted-foreground">
          {answer.model}・{(answer.latency_ms / 1000).toFixed(1)} 秒・ID {requestId}
        </p>
      )}
      {/* key：換了一次回答就重置回饋狀態 */}
      <Feedback key={requestId} requestId={requestId} refused={answer.refused} />
    </article>
  )
}

function ChunkDetails({ hit, cited }: { hit: Hit; cited?: boolean }) {
  const { chunk } = hit
  return (
    <details className="rounded-lg border px-3 py-2">
      <summary className="cursor-pointer">
        {chunk.doc_title} {chunk.article_no}
        {chunk.applies_to && (
          <span className="ml-2 rounded-full bg-amber-100 px-2 text-xs text-amber-900">
            {chunk.applies_to}
          </span>
        )}
        {cited && <span className="ml-2 text-xs text-green-700">已引用</span>}
      </summary>
      <p className="mt-2 whitespace-pre-line">{chunk.text}</p>
      <a href={chunk.source_url} target="_blank" rel="noreferrer" className="text-sm underline">
        開啟原文
      </a>
    </details>
  )
}

interface RetrievedHitsProps {
  retrieval: RetrievalResult
  citedIds: Set<string>
  /** 一般模式的標題 */
  title: string
  debug: boolean
  open?: boolean
}

/** debug 模式列出全部檢索結果與分數；一般模式只列沒被引用的條文，不給分數。 */
function RetrievedHits({ debug, ...props }: RetrievedHitsProps) {
  return debug ? <ScoredHits {...props} /> : <RelatedHits {...props} />
}

function RelatedHits({
  retrieval,
  citedIds,
  title,
  open = false,
}: Omit<RetrievedHitsProps, 'debug'>) {
  const hits = retrieval.hits.filter((hit) => !citedIds.has(hit.chunk_id))
  if (hits.length === 0) return null
  return (
    <details open={open} className="text-sm">
      <summary className="cursor-pointer text-muted-foreground">
        {title}（{hits.length}）
      </summary>
      <div className="mt-2 flex flex-col gap-1">
        {hits.map((hit) => (
          <ChunkDetails key={hit.chunk_id} hit={hit} />
        ))}
      </div>
    </details>
  )
}

function ScoredHits({ retrieval, citedIds, open = false }: Omit<RetrievedHitsProps, 'debug'>) {
  return (
    <details open={open} className="text-sm">
      <summary className="cursor-pointer text-muted-foreground">
        檢索結果・{retrieval.retriever.toUpperCase()}・{retrieval.hits.length} 筆・
        {Math.round(retrieval.latency_ms)} ms
      </summary>
      <ol className="mt-2 flex flex-col gap-1">
        {retrieval.hits.map((hit) => (
          <li key={hit.chunk_id} className="flex gap-2">
            <span className="w-6 text-muted-foreground">#{hit.rank}</span>
            <span className="w-14 tabular-nums">{hit.score.toFixed(2)}</span>
            <div className="flex-1">
              <ChunkDetails hit={hit} cited={citedIds.has(hit.chunk_id)} />
            </div>
          </li>
        ))}
      </ol>
    </details>
  )
}
