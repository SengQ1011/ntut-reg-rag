/**
 * 一次提問的狀態機：idle → retrieving → generating → done，任何一步都可能 → error。
 * 問題的學制說法模糊時 generating → clarify：先問學制，選了之後由上一層用新的 start 重送。
 * 純函式、不改舊狀態；React 那層（useHistory）只負責送請求與 dispatch。
 */
import type { ApiError } from '@/api/client'
import type { Answer, Program, RetrievalResult, StreamEvent } from '@/api/types'

interface Asked {
  query: string
  k: number
}

export type AskState =
  | { phase: 'idle' }
  | (Asked & { phase: 'retrieving'; startedAt: number })
  | (Asked & {
      phase: 'generating'
      startedAt: number
      requestId: string
      retrieval: RetrievalResult
    })
  | (Asked & { phase: 'done'; requestId: string; answer: Answer })
  | (Asked & {
      phase: 'clarify'
      retrieval: RetrievalResult | null
      options: Program[]
    })
  | (Asked & { phase: 'error'; retrieval: RetrievalResult | null; error: ApiError })

export type AskAction =
  | { type: 'start'; query: string; k: number; now: number }
  | { type: 'event'; event: StreamEvent }
  | { type: 'fail'; error: ApiError }

export const initialAskState: AskState = { phase: 'idle' }

function isInFlight(state: AskState): state is Extract<AskState, { startedAt: number }> {
  return state.phase === 'retrieving' || state.phase === 'generating'
}

export function askReducer(state: AskState, action: AskAction): AskState {
  if (action.type === 'start') {
    return { phase: 'retrieving', query: action.query, k: action.k, startedAt: action.now }
  }
  if (!isInFlight(state)) return state // 舊請求晚到的事件，直接忽略

  const { query, k } = state
  if (action.type === 'fail') {
    const retrieval = state.phase === 'generating' ? state.retrieval : null
    return { phase: 'error', query, k, retrieval, error: action.error }
  }
  const { event } = action
  if (event.type === 'retrieval') {
    return {
      phase: 'generating',
      query,
      k,
      startedAt: state.startedAt,
      requestId: event.requestId,
      retrieval: event.retrieval,
    }
  }
  if (event.type === 'clarify') {
    const retrieval = state.phase === 'generating' ? state.retrieval : null
    return {
      phase: 'clarify',
      query,
      k,
      retrieval,
      options: event.options,
    }
  }
  return { phase: 'done', query, k, requestId: event.requestId, answer: event.answer }
}
