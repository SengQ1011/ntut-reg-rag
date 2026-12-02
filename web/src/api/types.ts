/**
 * 前端用的 API 型別。資料形狀一律從 schema.gen.ts（npm run gen:api 由 FastAPI 產生）取，不手寫。
 */
import type { components } from './schema.gen'

type Schemas = components['schemas']

export type Answer = Schemas['Answer']
export type RetrievalResult = Schemas['RetrievalResult']
export type Hit = Schemas['Hit']
export type Chunk = Schemas['Chunk']
export type Citation = Schemas['Citation']
export type AskRequest = Schemas['AskRequest']
export type FeedbackRequest = Schemas['FeedbackRequest']
export type FeedbackReason = NonNullable<FeedbackRequest['reason']>

/**
 * /ask/stream 交給畫面的事件。OpenAPI 描述不了 SSE，所以事件外殼在這裡手寫；
 * 內容（retrieval、answer）仍用產生的型別。欄位要和 src/regrag/api/stream.py 一致。
 */
export type StreamEvent =
  | { type: 'retrieval'; requestId: string; retrieval: RetrievalResult }
  | { type: 'answer'; requestId: string; answer: Answer }

/** 和後端 src/regrag/api/app.py 的 AskRequest 限制一致。 */
export const ASK_LIMITS = { maxQueryChars: 500, minK: 1, maxK: 20, defaultK: 5 } as const

/** 和後端 src/regrag/api/feedback.py 的 MAX_COMMENT_CHARS 一致。 */
export const FEEDBACK_LIMITS = { maxCommentChars: 500 } as const
