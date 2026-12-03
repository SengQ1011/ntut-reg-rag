import type { CSSProperties } from 'react'

import type { Turn } from '@/features/history/historyState'
import { Feedback } from '@/features/feedback/Feedback'

import { AnswerCard } from './AnswerCard'
import { ErrorCard } from './ErrorCard'
import { LoadingCard } from './LoadingCard'
import { RefusedCard } from './RefusedCard'

interface ThreadTurnProps {
  turn: Turn
  /** 從 0 開始 */
  index: number
  expandFirst: boolean
  onRetry?: () => void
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

/** 一題的回答區：依狀態換卡片，完成後下面接動作列。 */
function TurnBody({
  turn,
  expandFirst,
  onRetry,
  onToast,
  onShowRegulations,
  debug,
}: Omit<ThreadTurnProps, 'index'>) {
  const { state } = turn
  switch (state.phase) {
    case 'retrieving':
      return <LoadingCard startedAt={state.startedAt} retrieval={null} debug={debug} />
    case 'generating':
      return <LoadingCard startedAt={state.startedAt} retrieval={state.retrieval} debug={debug} />
    case 'aborted':
      return <AbortedCard />
    case 'error':
      return (
        <ErrorCard
          error={state.error}
          retrieval={state.retrieval}
          onRetry={onRetry}
          debug={debug}
        />
      )
    case 'done': {
      const { answer, requestId } = state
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
            <AnswerCard
              answer={answer}
              requestId={requestId}
              expandFirst={expandFirst}
              debug={debug}
            />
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
  }
}

export function ThreadTurn({ index, ...props }: ThreadTurnProps) {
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
      <TurnBody {...props} />
    </section>
  )
}
