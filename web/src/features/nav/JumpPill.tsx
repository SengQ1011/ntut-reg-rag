import { useState } from 'react'
import { ChevronDown, ChevronUp } from 'lucide-react'

import { cn } from '@/lib/utils'

import { QuestionSheet } from './QuestionSheet'
import type { NavProps } from './QuestionRail'

/** 手機版：捲到較早的題目時，從輸入膠囊上緣滑下來蓋住它。外層要是 .composer-flip。 */
export function JumpPill({ questions, active, onJump }: NavProps) {
  const [sheetOpen, setSheetOpen] = useState(false)
  const last = questions.length - 1
  const isFirst = active <= 0
  const isLast = active >= last
  return (
    <>
      <div className={cn('jump-pill', !isLast && 'front')}>
        <button
          type="button"
          aria-label="上一題"
          aria-disabled={isFirst}
          onClick={() => !isFirst && onJump(active - 1)}
          className="jump-btn"
        >
          <ChevronUp size={22} strokeWidth={2.4} aria-hidden="true" />
        </button>
        <button
          type="button"
          aria-haspopup="dialog"
          aria-label={`第 ${active + 1} / ${questions.length} 題，展開題目清單`}
          onClick={() => setSheetOpen(true)}
          className="flex min-h-14 items-center gap-1.5 self-stretch px-2 text-[15px] font-bold whitespace-nowrap"
        >
          第 {active + 1} / {questions.length} 題
          <ChevronDown size={16} strokeWidth={2.4} aria-hidden="true" />
        </button>
        <button
          type="button"
          aria-label="下一題"
          aria-disabled={isLast}
          onClick={() => !isLast && onJump(active + 1)}
          className="jump-btn"
        >
          <ChevronDown size={22} strokeWidth={2.4} aria-hidden="true" />
        </button>
      </div>
      <QuestionSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        questions={questions}
        active={active}
        onJump={(index) => {
          setSheetOpen(false)
          onJump(index)
        }}
      />
    </>
  )
}
