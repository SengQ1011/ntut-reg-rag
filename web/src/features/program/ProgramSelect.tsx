import { ALL_PROGRAMS, PROGRAMS, type ProgramChoice } from '@/api/types'
import { programLabel } from '@/features/thread/programLabel'

const CHOICES: ProgramChoice[] = [...PROGRAMS, ALL_PROGRAMS]

interface ProgramSelectProps {
  /** null：還沒選過 */
  value: ProgramChoice | null
  onChange: (program: ProgramChoice) => void
}

/** 標題列的「我的學制」：問題沒寫學制時就用它。用原生 select，手機有系統的選單。 */
export function ProgramSelect({ value, onChange }: ProgramSelectProps) {
  return (
    <select
      aria-label="我的學制"
      title="問題沒寫學制時，用這個學制回答"
      value={value ?? ''}
      onChange={(event) => {
        const next = CHOICES.find((program) => program === event.target.value)
        if (next) onChange(next)
      }}
      className="focusable h-11 max-w-40 rounded-[10px] border border-(--border-control) bg-(--bg-surface) px-2 text-sm mobile:max-w-24"
    >
      {value === null && (
        <option value="" disabled>
          選學制
        </option>
      )}
      {CHOICES.map((program) => (
        <option key={program} value={program}>
          {programLabel(program)}
        </option>
      ))}
    </select>
  )
}
