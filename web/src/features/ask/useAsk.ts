import { useCallback, useEffect, useReducer, useRef } from 'react'

import { ApiError, askStream } from '@/api/client'

import { askReducer, initialAskState } from './askState'

export type AskFn = typeof askStream

const UNEXPECTED = '系統發生錯誤，請稍後再試'

/**
 * 送出問題並追蹤狀態。同一時間只跑一題：送出新問題會中止舊的請求並丟掉它的結果
 * （後端仍會跑完舊的那次 LLM，這是已知代價；前端不提供假的「取消」按鈕）。
 */
export function useAsk(askFn: AskFn = askStream) {
  const [state, dispatch] = useReducer(askReducer, initialAskState)
  const controllerRef = useRef<AbortController | null>(null)

  const ask = useCallback(
    async (query: string, k: number) => {
      controllerRef.current?.abort()
      const controller = new AbortController()
      controllerRef.current = controller
      dispatch({ type: 'start', query, k, now: Date.now() })
      try {
        for await (const event of askFn({ query, k }, controller.signal)) {
          if (controller.signal.aborted) return
          dispatch({ type: 'event', event })
        }
      } catch (error) {
        if (controller.signal.aborted) return // 被新問題取代，不是錯誤
        const apiError =
          error instanceof ApiError ? error : new ApiError(0, UNEXPECTED, false, null)
        dispatch({ type: 'fail', error: apiError })
      }
    },
    [askFn],
  )

  const retry = useCallback(() => {
    if (state.phase === 'error') void ask(state.query, state.k)
  }, [ask, state])

  useEffect(() => () => controllerRef.current?.abort(), [])

  return { state, ask, retry }
}
