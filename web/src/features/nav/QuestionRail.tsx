import { cn } from '@/lib/utils'

export interface NavProps {
  questions: string[]
  /** 目前所在題，從 0 開始 */
  active: number
  onJump: (index: number) => void
}

interface QuestionRailProps extends NavProps {
  /** 窄畫面平常藏起來，捲動時才顯示；寬畫面一直顯示（CSS 控制） */
  scrolling: boolean
}

/** 桌機右側的題目導覽：一題一個圓點。 */
export function QuestionRail({ questions, active, scrolling, onJump }: QuestionRailProps) {
  return (
    <nav aria-label="跳到之前的問題" className={cn('question-rail', !scrolling && 'off')}>
      <span aria-hidden="true" className="absolute inset-y-4 left-1/2 w-px bg-(--bg-control-off)" />
      {questions.map((question, index) => (
        <a
          key={index}
          href={`#turn-${index + 1}`}
          aria-label={`第 ${index + 1} 題：${question}`}
          aria-current={index === active ? 'true' : undefined}
          onClick={(event) => {
            event.preventDefault()
            onJump(index)
          }}
          className="rail-node"
        >
          <span className={cn('rail-dot', index === active && 'on')} />
          <span aria-hidden="true" className="rail-tip">
            {question}
          </span>
        </a>
      ))}
    </nav>
  )
}
