/** 對話存在 localStorage，只存完成的回答。讀寫失敗就只留在記憶體，頁面不能壞。 */
import type { Answer, Program, ProgramChoice } from '@/api/types'

import type { Turn } from './historyState'

export const HISTORY_KEY = 'regrag.history.v1'
export const MAX_SAVED_TURNS = 20

interface SavedTurn {
  id: string
  query: string
  k: number
  requestId: string
  answer: Answer
  program?: ProgramChoice
  applied?: Program[]
}

type Json = Record<string, unknown>

const isObject = (value: unknown): value is Json => typeof value === 'object' && value !== null

/** 畫面會直接讀這些欄位，缺了會壞掉，所以每一條 hit 都檢查。 */
function isHit(value: unknown): boolean {
  return (
    isObject(value) &&
    typeof value.chunk_id === 'string' &&
    isObject(value.chunk) &&
    typeof value.chunk.doc_title === 'string' &&
    typeof value.chunk.text === 'string'
  )
}

function isAnswer(value: unknown): value is Answer {
  return (
    isObject(value) &&
    typeof value.answer === 'string' &&
    Array.isArray(value.citations) &&
    value.citations.every((item) => isObject(item) && typeof item.chunk_id === 'string') &&
    isObject(value.retrieval) &&
    Array.isArray(value.retrieval.hits) &&
    value.retrieval.hits.every(isHit)
  )
}

/** 學制是畫面上的文字，形狀對就好；值不在清單裡也只是顯示出來。舊版存的沒有這兩欄。 */
function isProgramInfo(value: Json): boolean {
  const { program, applied } = value
  return (
    (program === undefined || typeof program === 'string') &&
    (applied === undefined ||
      (Array.isArray(applied) && applied.every((item) => typeof item === 'string')))
  )
}

function isSavedTurn(value: unknown): value is SavedTurn {
  return (
    isObject(value) &&
    typeof value.id === 'string' &&
    typeof value.query === 'string' &&
    typeof value.k === 'number' &&
    typeof value.requestId === 'string' &&
    isAnswer(value.answer) &&
    isProgramInfo(value)
  )
}

function restore({ id, query, k, requestId, answer, program, applied }: SavedTurn): Turn {
  return {
    id,
    query,
    k,
    restored: true,
    state: { phase: 'done', query, k, requestId, answer },
    ...(program !== undefined && { program }),
    ...(applied !== undefined && { applied }),
  }
}

function toSaved(turn: Turn): SavedTurn[] {
  // 重新選到一半：存原回答，這時重新整理才不會弄丟
  const { state, program, applied } = turn.previous ?? turn
  if (state.phase !== 'done') return []
  const { requestId, answer } = state
  const { id, query, k } = turn
  return [{ id, query, k, requestId, answer, program, applied }]
}

function removeHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_KEY)
  } catch {
    // 刪不掉就算了，下次讀到壞資料一樣會丟掉
  }
}

/** 形狀不對就整份丟掉，不要只救一半。 */
export function loadHistory(): Turn[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_KEY)
    if (raw === null) return []
    const saved: unknown = JSON.parse(raw)
    if (Array.isArray(saved) && saved.every(isSavedTurn)) return saved.map(restore)
  } catch {
    // JSON 壞了或 localStorage 不能用，往下當作沒有紀錄
  }
  removeHistory()
  return []
}

export function saveHistory(turns: Turn[]): void {
  const saved = turns.flatMap(toSaved).slice(-MAX_SAVED_TURNS)
  if (saved.length === 0) {
    removeHistory()
    return
  }
  try {
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(saved))
  } catch {
    // 空間滿或被擋：只留在記憶體
  }
}
