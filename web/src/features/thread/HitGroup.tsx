import { useId, useState } from 'react'

import type { Hit } from '@/api/types'
import { Chevron, Expandable } from '@/components/Expandable'

import { CitationRow } from './CitationRow'

/** 卡片最下面整組收合的條文（其他相關條文、檢索到的條文），負 margin 貼齊卡片邊緣。 */
export function HitGroup({ title, note, hits }: { title: string; note: string; hits: Hit[] }) {
  const [open, setOpen] = useState(false)
  const bodyId = useId()
  if (hits.length === 0) return null
  return (
    <div className="-mx-8 -mb-7 flex flex-col overflow-hidden rounded-[0_0_15px_3px] border-t border-dashed border-(--border-divider) bg-(--bg-subtle) mobile:-mx-[18px] mobile:-mb-5">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={bodyId}
        onClick={() => setOpen(!open)}
        className="focusable flex min-h-11 w-full flex-wrap items-center gap-2.5 px-8 py-3 text-left outline-offset-[-2px]! mobile:px-[18px]"
      >
        <Chevron open={open} />
        <span className="grow text-[15px] font-medium">{title}</span>
        <span className="text-[13px] text-(--fg-muted)">{note}</span>
      </button>
      <Expandable id={bodyId} open={open}>
        <div className="border-t border-dashed border-(--border-divider-2) px-8 pt-0.5 pb-2 mobile:px-[18px]">
          {hits.map((hit) => (
            <CitationRow key={hit.chunk_id} chunk={hit.chunk} />
          ))}
        </div>
      </Expandable>
    </div>
  )
}
