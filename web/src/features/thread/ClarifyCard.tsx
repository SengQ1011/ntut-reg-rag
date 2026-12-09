import { GraduationCap } from 'lucide-react'

import { ALL_PROGRAMS, type Program, type ProgramChoice, type RetrievalResult } from '@/api/types'

import { DebugPanel } from './DebugPanel'
import { programLabel } from './programLabel'

interface ClarifyCardProps {
  options: Program[]
  /** 不是最後一題時不給：已經送出別的問題，這題不能再選 */
  onChoose?: (program: ProgramChoice) => void
  retrieval: RetrievalResult | null
  /** 重新選學制時才給：收起按鈕，回到原回答 */
  onCancel?: () => void
  debug?: boolean
}

const CHOICE_CLASS =
  'focusable flex min-h-11 items-center rounded-[10px] border border-(--border-control) bg-(--bg-surface) px-4 text-[15px] font-semibold text-(--fg-accent) hover:border-(--border-accent) hover:bg-(--bg-accent-soft)'

/** 各學制規定不同：先問使用者是哪個學制，選了之後同一題就地換成回答。 */
export function ClarifyCard({
  options,
  onChoose,
  onCancel,
  retrieval,
  debug = false,
}: ClarifyCardProps) {
  const choices: ProgramChoice[] = [...options, ALL_PROGRAMS]
  return (
    <article className="answer-card">
      <div className="flex items-start gap-3.5">
        <span className="flex shrink-0 pt-[3px] text-(--fg-accent)">
          <GraduationCap size={22} aria-hidden="true" />
        </span>
        <div className="flex min-w-0 grow flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <span className="text-lg font-bold">各學制的規定不同，你是哪個學制？</span>
            <p className="text-[15px] text-(--fg-muted)">
              {onChoose
                ? '選學制後，只看該學制和各學制共用的條文。'
                : '你送出了新問題，這題沒有選學制。'}
            </p>
          </div>
          {onChoose && (
            <div className="flex flex-wrap items-center gap-2">
              <div role="group" aria-label="選擇學制" className="contents">
                {choices.map((program) => (
                  <button
                    key={program}
                    type="button"
                    onClick={() => onChoose(program)}
                    className={CHOICE_CLASS}
                  >
                    {programLabel(program)}
                  </button>
                ))}
              </div>
              {onCancel && (
                <button
                  type="button"
                  onClick={onCancel}
                  className="focusable min-h-11 px-2 text-[15px] text-(--fg-muted) underline hover:text-(--fg-accent)"
                >
                  取消
                </button>
              )}
            </div>
          )}
        </div>
      </div>
      {debug && retrieval && <DebugPanel retrieval={retrieval} />}
    </article>
  )
}
