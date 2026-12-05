/** 對話存在 localStorage，只存完成的題。讀寫失敗就只留在記憶體，頁面不能壞。 */
import type { Answer } from '@/api/types'

import type { Turn } from './historyState'

export const HISTORY_KEY = 'regrag.history.v1'
export const MAX_SAVED_TURNS = 20

interface SavedTurn {
  id: string
  query: string
  k: number
  requestId: string
  answer: Answer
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

function isSavedTurn(value: unknown): value is SavedTurn {
  return (
    isObject(value) &&
    typeof value.id === 'string' &&
    typeof value.query === 'string' &&
    typeof value.k === 'number' &&
    typeof value.requestId === 'string' &&
    isAnswer(value.answer)
  )
}

function restore({ id, query, k, requestId, answer }: SavedTurn): Turn {
  return { id, query, k, restored: true, state: { phase: 'done', query, k, requestId, answer } }
}

function toSaved(turn: Turn): SavedTurn[] {
  if (turn.state.phase !== 'done') return []
  const { requestId, answer } = turn.state
  return [{ id: turn.id, query: turn.query, k: turn.k, requestId, answer }]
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
