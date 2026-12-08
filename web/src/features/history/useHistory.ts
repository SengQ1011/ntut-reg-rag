import { useCallback, useEffect, useReducer, useRef, useState } from 'react'

import { ApiError, askStream } from '@/api/client'
import type { AskRequest, ProgramChoice } from '@/api/types'
import { loadProgram, saveProgram } from '@/features/program/preference'
import { newId } from '@/lib/id'

import {
  canChoose,
  canRechoose,
  canRetry,
  historyReducer,
  initialHistory,
  isInFlight,
  type Turn,
} from './historyState'
import { loadHistory, saveHistory } from './storage'

export type AskFn = typeof askStream

/** 清除後可以復原的時間；到了才真的刪 localStorage */
export const UNDO_MS = 5000

const UNEXPECTED = '系統發生錯誤，請稍後再試'

const doneKey = (turns: Turn[]) =>
  turns
    .filter((turn) => turn.state.phase === 'done')
    .map((turn) => turn.id)
    .join(' ')

/** 沒有的學制欄位就不帶 */
function requestFor(
  query: string,
  k: number,
  program: ProgramChoice | undefined,
  fallback: ProgramChoice | null,
): AskRequest {
  return { query, k, ...(program && { program }), ...(fallback && { default_program: fallback }) }
}

/**
 * 整串對話。同一時間只跑一題：送出新問題會中止舊的請求，舊題留在清單裡標成已中止
 * （後端仍會跑完舊的那次 LLM，這是已知代價；前端不提供假的「停止」按鈕）。
 */
export function useHistory(askFn: AskFn = askStream) {
  const [state, dispatch] = useReducer(historyReducer, undefined, () =>
    initialHistory(loadHistory()),
  )
  const { turns, cleared, expandedTurnId } = state
  const controllerRef = useRef<AbortController | null>(null)
  const savedKeyRef = useRef(doneKey(turns))
  const [defaultProgram, setProgramState] = useState(loadProgram)

  const setDefaultProgram = useCallback((program: ProgramChoice) => {
    setProgramState(program)
    saveProgram(program)
  }, [])

  const run = useCallback(
    async (request: AskRequest, id: string) => {
      controllerRef.current?.abort()
      const controller = new AbortController()
      controllerRef.current = controller
      try {
        for await (const event of askFn(request, controller.signal)) {
          if (controller.signal.aborted) return
          dispatch({ type: 'event', id, event })
        }
      } catch (error) {
        if (controller.signal.aborted) return // 被新問題取代，不是錯誤
        const apiError =
          error instanceof ApiError ? error : new ApiError(0, UNEXPECTED, false, null)
        dispatch({ type: 'fail', id, error: apiError })
      }
    },
    [askFn],
  )

  const ask = useCallback(
    (query: string, k: number) => {
      const id = newId()
      const needsProgram = defaultProgram === null
      dispatch({ type: 'ask', id, query, k, now: Date.now(), needsProgram })
      if (needsProgram) {
        controllerRef.current?.abort() // 舊題已標成中止，請求也要停
        return
      }
      void run(requestFor(query, k, undefined, defaultProgram), id)
    },
    [run, defaultProgram],
  )

  const retry = useCallback(
    (id: string) => {
      const last = turns.at(-1)
      if (!last || !canRetry(turns, id)) return
      dispatch({ type: 'retry', id, now: Date.now() })
      void run(requestFor(last.query, last.k, last.program, defaultProgram), id)
    },
    [run, turns, defaultProgram],
  )

  const choose = useCallback(
    (id: string, program: ProgramChoice) => {
      const last = turns.at(-1)
      if (!last || !canChoose(turns, id)) return
      dispatch({ type: 'choose', id, program, now: Date.now() })
      if (last.setup) {
        setDefaultProgram(program)
        void run(requestFor(last.query, last.k, undefined, program), id)
      } else {
        void run(requestFor(last.query, last.k, program, defaultProgram), id)
      }
    },
    [run, turns, defaultProgram, setDefaultProgram],
  )

  const rechoose = useCallback(
    (id: string) => {
      if (canRechoose(turns, id)) dispatch({ type: 'rechoose', id })
    },
    [turns],
  )

  const cancelRechoose = useCallback((id: string) => dispatch({ type: 'cancelRechoose', id }), [])

  const clear = useCallback(() => dispatch({ type: 'clear' }), [])
  const undo = useCallback(() => dispatch({ type: 'undo' }), [])

  useEffect(() => () => controllerRef.current?.abort(), [])

  useEffect(() => {
    if (!cleared) return
    const timer = window.setTimeout(() => dispatch({ type: 'commitClear' }), UNDO_MS)
    return () => window.clearTimeout(timer)
  }, [cleared])

  // 完成的題有增減、清除生效時才寫；還能復原的期間不動 localStorage
  useEffect(() => {
    const key = doneKey(turns)
    if (cleared || key === savedKeyRef.current) return
    savedKeyRef.current = key
    saveHistory(turns)
  }, [turns, cleared])

  return {
    turns,
    expandedTurnId,
    busy: turns.some(isInFlight),
    canUndo: cleared !== null,
    defaultProgram,
    setDefaultProgram,
    ask,
    retry,
    choose,
    rechoose,
    cancelRechoose,
    clear,
    undo,
  }
}
