/**
 * 整串對話的狀態：Turn[] 依時間排，每題各有一份 askState。純函式、不改舊狀態；
 * React 那層（useHistory）只負責送請求與 dispatch。
 */
import type { ApiError } from '@/api/client'
import type { Program, ProgramChoice, StreamEvent } from '@/api/types'
import { askReducer, initialAskState, type AskState } from '@/features/ask/askState'

export interface AbortedState {
  phase: 'aborted'
  query: string
  k: number
}

export type TurnState = Exclude<AskState, { phase: 'idle' }> | AbortedState

export interface Turn {
  id: string
  query: string
  k: number
  state: TurnState
  /** 從 localStorage 還原的 */
  restored: boolean
  /** 反問後使用者選的學制；沒問過就沒有 */
  program?: ProgramChoice
  /** 上次反問的選項，「重新選」時再列一次 */
  options?: Program[]
}

export interface HistoryState {
  turns: Turn[]
  /** 清除後還能復原的那一份；null 代表沒有可復原的 */
  cleared: Turn[] | null
  /** 這次載入頁面第一則完成的回答，它的第一條引用預設展開。設定後就不再換 */
  expandedTurnId: string | null
}

export type HistoryAction =
  | { type: 'ask'; id: string; query: string; k: number; now: number }
  | { type: 'retry'; id: string; now: number }
  | { type: 'choose'; id: string; program: ProgramChoice; now: number }
  | { type: 'rechoose'; id: string }
  | { type: 'event'; id: string; event: StreamEvent }
  | { type: 'fail'; id: string; error: ApiError }
  | { type: 'clear' }
  | { type: 'undo' }
  | { type: 'commitClear' }

export function initialHistory(turns: Turn[] = []): HistoryState {
  return { turns, cleared: null, expandedTurnId: null }
}

export function isInFlight(turn: Turn): boolean {
  return turn.state.phase === 'retrieving' || turn.state.phase === 'generating'
}

/** 只有最後一題、而且錯誤可以重試時才能重試。 */
export function canRetry(turns: Turn[], id: string): boolean {
  const last = turns.at(-1)
  return last?.id === id && last.state.phase === 'error' && last.state.error.retryable
}

/** 只有最後一題、正在問學制時才能選。 */
export function canChoose(turns: Turn[], id: string): boolean {
  const last = turns.at(-1)
  return last?.id === id && last.state.phase === 'clarify'
}

/** 最後一題選過學制、而且不在生成中，才能重新選。 */
export function canRechoose(turns: Turn[], id: string): boolean {
  const last = turns.at(-1)
  return (
    last?.id === id &&
    last.program !== undefined &&
    last.options !== undefined &&
    !isInFlight(last) &&
    last.state.phase !== 'clarify'
  )
}

function startState(query: string, k: number, now: number): TurnState {
  return askReducer(initialAskState, { type: 'start', query, k, now }) as TurnState
}

function abort(turn: Turn): Turn {
  if (!isInFlight(turn)) return turn
  return { ...turn, state: { phase: 'aborted', query: turn.query, k: turn.k } }
}

function ask(state: HistoryState, action: Extract<HistoryAction, { type: 'ask' }>): HistoryState {
  const { id, query, k, now } = action
  const turn: Turn = { id, query, k, state: startState(query, k, now), restored: false }
  // 還能復原時送出新問題，視同清除生效
  return { ...state, turns: [...state.turns.map(abort), turn], cleared: null }
}

function choose(
  state: HistoryState,
  { id, program, now }: Extract<HistoryAction, { type: 'choose' }>,
): HistoryState {
  if (!canChoose(state.turns, id)) return state
  return {
    ...state,
    turns: replaceTurn(state.turns, id, (turn) => ({
      ...turn,
      program,
      options: turn.state.phase === 'clarify' ? turn.state.options : turn.options,
      state: startState(turn.query, turn.k, now),
    })),
  }
}

function rechoose(state: HistoryState, id: string): HistoryState {
  if (!canRechoose(state.turns, id)) return state
  return {
    ...state,
    turns: replaceTurn(state.turns, id, ({ program: _program, ...turn }) => ({
      ...turn,
      state: {
        phase: 'clarify',
        query: turn.query,
        k: turn.k,
        retrieval: null,
        options: turn.options ?? [],
      },
    })),
  }
}

function replaceTurn(turns: Turn[], id: string, next: (turn: Turn) => Turn): Turn[] {
  return turns.map((turn) => (turn.id === id ? next(turn) : turn))
}

function progress(
  state: HistoryState,
  action: Extract<HistoryAction, { type: 'event' | 'fail' }>,
): HistoryState {
  const turn = state.turns.find((item) => item.id === action.id)
  if (!turn || !isInFlight(turn)) return state // 已中止或已清掉的題晚到的事件
  const next = askReducer(turn.state as AskState, action) as TurnState
  const isFirstAnswer =
    state.expandedTurnId === null && next.phase === 'done' && !next.answer.refused
  return {
    ...state,
    turns: replaceTurn(state.turns, turn.id, (item) => ({ ...item, state: next })),
    expandedTurnId: isFirstAnswer ? turn.id : state.expandedTurnId,
  }
}

export function historyReducer(state: HistoryState, action: HistoryAction): HistoryState {
  switch (action.type) {
    case 'ask':
      return ask(state, action)
    case 'retry':
      if (!canRetry(state.turns, action.id)) return state
      return {
        ...state,
        turns: replaceTurn(state.turns, action.id, (turn) => ({
          ...turn,
          state: startState(turn.query, turn.k, action.now),
        })),
      }
    case 'choose':
      return choose(state, action)
    case 'rechoose':
      return rechoose(state, action.id)
    case 'event':
    case 'fail':
      return progress(state, action)
    case 'clear':
      if (state.turns.length === 0 || state.turns.some(isInFlight)) return state
      return { ...state, turns: [], cleared: state.turns }
    case 'undo':
      return state.cleared ? { ...state, turns: state.cleared, cleared: null } : state
    case 'commitClear':
      return state.cleared ? { ...state, cleared: null } : state
  }
}
