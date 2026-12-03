import { useCallback, useEffect, useReducer, useRef } from 'react'

import { ApiError, askStream } from '@/api/client'
import { newId } from '@/lib/id'

import { canRetry, historyReducer, initialHistory, isInFlight, type Turn } from './historyState'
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

  const run = useCallback(
    async (id: string, query: string, k: number) => {
      controllerRef.current?.abort()
      const controller = new AbortController()
      controllerRef.current = controller
      try {
        for await (const event of askFn({ query, k }, controller.signal)) {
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
      dispatch({ type: 'ask', id, query, k, now: Date.now() })
      void run(id, query, k)
    },
    [run],
  )

  const retry = useCallback(
    (id: string) => {
      const last = turns.at(-1)
      if (!last || !canRetry(turns, id)) return
      dispatch({ type: 'retry', id, now: Date.now() })
      void run(id, last.query, last.k)
    },
    [run, turns],
  )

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
    ask,
    retry,
    clear,
    undo,
  }
}
