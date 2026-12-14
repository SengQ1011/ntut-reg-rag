import { useId, useState } from 'react'

import type { Chunk } from '@/api/types'
import { Chevron, Expandable } from '@/components/Expandable'

/** 一條條文：點整列展開原文。引用、其他相關、已找到的條文共用。 */
export function CitationRow({
  chunk,
  defaultOpen = false,
}: {
  chunk: Chunk
  defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen)
  const bodyId = useId()
  return (
    <div className="border-t border-(--border-row) first:border-t-0">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setOpen(!open)}
        className="group focusable flex min-h-11 w-full items-center gap-2.5 py-2 text-left text-[15px]"
      >
        <Chevron open={open} />
        <span className="flex min-w-0 grow flex-wrap items-baseline gap-x-2.5">
          <span className="font-medium text-(--fg-accent) group-hover:text-(--fg-accent-hover)">
            {chunk.doc_title}　{chunk.article_no}
          </span>
          {chunk.applies_to && (
            <span className="rounded-md bg-(--bg-warning-soft) px-2 py-px text-[13px] text-(--fg-warning)">
              適用 {chunk.applies_to}
            </span>
          )}
          {chunk.chapter && <span className="text-[13px] text-(--fg-muted)">{chunk.chapter}</span>}
        </span>
      </button>
      <Expandable id={bodyId} open={open}>
        <blockquote className="mb-1.5 ml-[26px] border-l-2 border-(--border-control) py-0.5 pl-4 font-serif text-[15px] leading-loose whitespace-pre-line text-(--fg-body)">
          {chunk.text}
        </blockquote>
        <p className="mb-2.5 ml-[42px] flex flex-wrap items-center gap-3 text-[13px] text-(--fg-muted)">
          <span>
            {chunk.office}
            {chunk.amended_date && `・最後修正 ${chunk.amended_date}`}
          </span>
          <a
            href={chunk.source_url}
            target="_blank"
            rel="noreferrer"
            className="open-link focusable"
          >
            開啟原文 ↗
          </a>
        </p>
      </Expandable>
    </div>
  )
}
