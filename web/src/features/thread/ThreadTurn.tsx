import type { CSSProperties } from 'react'

import { PROGRAMS, type ProgramChoice } from '@/api/types'

import type { Turn } from '@/features/history/historyState'
import { Feedback } from '@/features/feedback/Feedback'

import { AnswerCard } from './AnswerCard'
import { ClarifyCard, type ClarifyKind } from './ClarifyCard'
import { ErrorCard } from './ErrorCard'
import { LoadingCard } from './LoadingCard'
import { scopeLabel } from './programLabel'
import { RefusedCard } from './RefusedCard'

interface ThreadTurnProps {
  turn: Turn
  /** 從 0 開始 */
  index: number
  expandFirst: boolean
  onRetry?: () => void
  /** 正在問學制、而且是最後一題時才給 */
  onChoose?: (program: ProgramChoice) => void
  /** 可以重新選學制時才給 */
  onRechoose?: () => void
  /** 重新選到一半、可以取消時才給 */
  onCancelRechoose?: () => void
  onToast: (text: string) => void
  onShowRegulations?: (opener: HTMLElement) => void
  debug?: boolean
}

function AbortedCard() {
  return (
    <article className="answer-card">
      <p className="text-[15px] text-(--fg-muted)">已中止：你送出了新問題</p>
    </article>
  )
}

type TurnBodyProps = Omit<ThreadTurnProps, 'index' | 'onRechoose'>
type DoneState = Extract<Turn['state'], { phase: 'done' }>

function clarifyKind(setup: boolean | undefined, optionCount: number): ClarifyKind {
  if (setup) return 'setup'
  // 模糊說法只會列出其中幾個；全部列出的是使用者自己要換
  return optionCount === PROGRAMS.length ? 'rechoose' : 'ambiguous'
}

/** 還沒有回答時的卡片；完成的題沒有。 */
function StatusCard({ turn, onRetry, onChoose, onCancelRechoose, debug }: TurnBodyProps) {
  const { state, previous } = turn
  switch (state.phase) {
    case 'retrieving':
      return <LoadingCard startedAt={state.startedAt} retrieval={null} debug={debug} />
    case 'generating':
      return <LoadingCard startedAt={state.startedAt} retrieval={state.retrieval} debug={debug} />
    case 'aborted':
      return <AbortedCard />
    case 'clarify':
      return (
        <>
          <ClarifyCard
            kind={clarifyKind(turn.setup, state.options.length)}
            options={state.options}
            onChoose={onChoose}
            onCancel={onCancelRechoose}
            retrieval={state.retrieval}
            debug={debug}
          />
          {previous && (
            <p className="-mb-2 text-sm text-(--fg-muted)">
              原本的回答（學制：{scopeLabel(previous.program, previous.applied)}）
            </p>
          )}
        </>
      )
    case 'error':
      return (
        <ErrorCard
          error={state.error}
          retrieval={state.retrieval}
          onRetry={onRetry}
          debug={debug}
        />
      )
    case 'done':
      return null
  }
}

/** 完成的回答，下面接動作列。 */
function DoneCards({
  done,
  expandFirst,
  onToast,
  onShowRegulations,
  debug,
}: TurnBodyProps & { done: DoneState }) {
  const { answer, requestId } = done
  return (
    <>
      {answer.refused ? (
        <RefusedCard
          answer={answer}
          requestId={requestId}
          onShowRegulations={onShowRegulations}
          debug={debug}
        />
      ) : (
        <AnswerCard answer={answer} requestId={requestId} expandFirst={expandFirst} debug={debug} />
      )}
      {/* key：換了一次回答就重置回饋狀態 */}
      <Feedback
        key={requestId}
        requestId={requestId}
        refused={answer.refused}
        answerText={answer.answer}
        onToast={onToast}
      />
    </>
  )
}

/** 一題的回答區。重新選學制時，原回答留在按鈕下面。 */
function TurnBody(props: TurnBodyProps) {
  const { state, previous } = props.turn
  const kept = state.phase === 'clarify' ? previous?.state : undefined
  const done = state.phase === 'done' ? state : kept
  // 兩個位置固定，原回答才不會在重新選、取消時重新建立
  return (
    <>
      <StatusCard {...props} />
      {done && <DoneCards {...props} done={done} />}
    </>
  )
}

/** 這題用的學制，放在提問下面；最後一題可以重新選。 */
function ProgramLine({ label, onRechoose }: { label: string; onRechoose?: () => void }) {
  return (
    <p className="-mt-2 flex flex-wrap items-center justify-end gap-1 text-sm text-(--fg-muted)">
      學制：{label}
      {onRechoose && (
        <>
          <span aria-hidden="true">·</span>
          <button
            type="button"
            onClick={onRechoose}
            className="focusable min-h-11 px-1 text-(--fg-accent) underline hover:text-(--fg-accent-hover)"
          >
            重新選
          </button>
        </>
      )}
    </p>
  )
}

export function ThreadTurn({ index, onRechoose, ...props }: ThreadTurnProps) {
  const { program, applied, state } = props.turn
  const label = scopeLabel(program, applied)
  return (
    <section
      id={`turn-${index + 1}`}
      data-turn={index}
      style={{ '--turn-index': index } as CSSProperties}
      className="flex scroll-mt-10 flex-col gap-5"
    >
      <div className="flex justify-end">
        <p className="max-w-[78%] rounded-[16px_16px_4px_16px] bg-(--bg-accent) px-[18px] py-3 text-base leading-[1.6] wrap-anywhere whitespace-pre-line text-(--fg-on-accent)">
          {props.turn.query}
        </p>
      </div>
      {label !== undefined && state.phase !== 'clarify' && (
        <ProgramLine label={label} onRechoose={onRechoose} />
      )}
      <TurnBody {...props} />
    </section>
  )
}
