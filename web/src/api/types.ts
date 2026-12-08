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
/** 使用者選的學制；「全部」代表各學制都看 */
export type ProgramChoice = NonNullable<AskRequest['program']>
export type Program = Exclude<ProgramChoice, typeof ALL_PROGRAMS>
/** 和後端 src/regrag/llm/programs.py 的 ALL_PROGRAMS 一致 */
export const ALL_PROGRAMS = '全部'
/** 依學則篇次；和後端的 PROGRAMS 一致 */
export const PROGRAMS = [
  '大學部',
  '進修部二年制',
  '進修部四年制',
  '研究所',
  '碩士在職專班',
  '五專部',
] as const satisfies readonly Program[]

/**
 * /ask/stream 交給畫面的事件。OpenAPI 描述不了 SSE，所以事件外殼在這裡手寫；
 * 內容（retrieval、answer）仍用產生的型別。欄位要和 src/regrag/api/stream.py 一致。
 */
export type StreamEvent =
  /** programs：這題篩成的學制，空的代表不篩 */
  | { type: 'retrieval'; requestId: string; retrieval: RetrievalResult; programs: Program[] }
  | { type: 'answer'; requestId: string; answer: Answer }
  /** 問題的說法對到不只一個學制，要先問使用者；不會再有 answer */
  | { type: 'clarify'; requestId: string; options: Program[] }

/** 和後端 src/regrag/api/app.py 的 AskRequest 限制一致。 */
export const ASK_LIMITS = { maxQueryChars: 500, minK: 1, maxK: 20, defaultK: 5 } as const

/** 和後端 src/regrag/api/feedback.py 的 MAX_COMMENT_CHARS 一致。 */
export const FEEDBACK_LIMITS = { maxCommentChars: 500 } as const
