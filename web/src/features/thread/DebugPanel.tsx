import type { RetrievalResult } from '@/api/types'

/** ?debug 才出現：全部檢索結果的分數，回答完成後另外有模型、秒數與 request ID。 */
export function DebugPanel({
  retrieval,
  citedIds,
  summary,
}: {
  retrieval: RetrievalResult
  citedIds?: ReadonlySet<string>
  summary?: string
}) {
  return (
    <details
      open
      className="rounded-lg border border-(--border-card) bg-(--bg-subtle) p-3 text-[13px]"
    >
      <summary className="cursor-pointer text-(--fg-muted)">
        檢索結果・{retrieval.retriever.toUpperCase()}・{retrieval.hits.length} 筆・
        {Math.round(retrieval.latency_ms)} ms
      </summary>
      <ol className="mt-2 flex flex-col gap-1">
        {retrieval.hits.map((hit) => (
          <li key={hit.chunk_id} className="flex gap-2">
            <span className="w-6 text-(--fg-muted)">#{hit.rank}</span>
            <span className="w-14 tabular-nums">{hit.score.toFixed(2)}</span>
            <span className="min-w-0 break-all">{hit.chunk_id}</span>
            {citedIds?.has(hit.chunk_id) && (
              <span className="shrink-0 text-(--fg-success)">已引用</span>
            )}
          </li>
        ))}
      </ol>
      {summary && <p className="mt-2 break-all text-(--fg-muted)">{summary}</p>}
    </details>
  )
}
