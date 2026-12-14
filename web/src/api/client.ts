/**
 * 呼叫後端 API。錯誤一律轉成 ApiError，畫面只要處理一種錯誤。
 * 狀態碼的意義見 src/regrag/api/errors.py；status 0 代表沒拿到伺服器的回應（斷線等）。
 */
import { parseSse, type SseMessage } from './sse'
import type {
  Answer,
  AskRequest,
  FeedbackRequest,
  Program,
  RetrievalResult,
  StreamEvent,
} from './types'

export const REQUEST_ID_HEADER = 'X-Request-ID'

/**
 * 沒有 error 事件可看時，用狀態碼判斷；要和 src/regrag/api/errors.py 的 retryable 一致。
 * 503 只代表模型服務連不到或逾時；模型沒 pull 等要人處理的錯誤是 500。
 */
const RETRYABLE_STATUSES: ReadonlySet<number> = new Set([502, 503])

const MESSAGES = {
  network: '無法連線到伺服器，請確認服務已啟動',
  incomplete: '連線中斷，沒有收到完整回答',
  invalidQuery: '問題格式不符：不能空白，且最多 500 字',
  unknown: '系統發生錯誤，請稍後再試',
} as const

export class ApiError extends Error {
  readonly status: number
  readonly detail: string
  /** 同一題原樣重送有沒有機會成功。有回應時由後端決定（目前是 502、503）；斷線一律可以 */
  readonly retryable: boolean
  /** 回報問題時拿它 grep 後端的 request log；沒連上伺服器時為 null */
  readonly requestId: string | null

  constructor(status: number, detail: string, retryable: boolean, requestId: string | null) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.retryable = retryable
    this.requestId = requestId
  }
}

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

async function postJson(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  try {
    return await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if (isAbort(error)) throw error
    throw new ApiError(0, MESSAGES.network, true, null)
  }
}

/** 非 2xx 的回應。後端的 detail 是給使用者看的字串；pydantic 驗證錯誤則是陣列，換成固定文字。 */
async function errorFromResponse(response: Response): Promise<ApiError> {
  const requestId = response.headers.get(REQUEST_ID_HEADER)
  const body: unknown = await response.json().catch(() => null)
  const detail =
    body && typeof body === 'object' && 'detail' in body && typeof body.detail === 'string'
      ? body.detail
      : response.status === 422
        ? MESSAGES.invalidQuery
        : MESSAGES.unknown
  return new ApiError(response.status, detail, RETRYABLE_STATUSES.has(response.status), requestId)
}

interface ErrorEventData {
  request_id: string
  status: number
  detail: string
  retryable: boolean
}

/** 收到一半斷線時 reader 會丟 TypeError，統一轉成 ApiError。 */
async function* readEvents(
  body: ReadableStream<Uint8Array>,
  requestId: string | null,
): AsyncGenerator<SseMessage> {
  try {
    yield* parseSse(body)
  } catch (error) {
    if (isAbort(error)) throw error
    throw new ApiError(0, MESSAGES.incomplete, true, requestId)
  }
}

/**
 * 問一題：先交出檢索結果，再交出回答或反問（要先選學制）。中途失敗丟 ApiError；被 signal 取消時丟 AbortError。
 */
export async function* askStream(
  request: AskRequest,
  signal?: AbortSignal,
): AsyncGenerator<StreamEvent> {
  const response = await postJson('/ask/stream', request, signal)
  if (!response.ok) throw await errorFromResponse(response)
  const requestId = response.headers.get(REQUEST_ID_HEADER)
  if (!response.body) throw new ApiError(0, MESSAGES.incomplete, false, requestId)

  for await (const message of readEvents(response.body, requestId)) {
    const data: unknown = JSON.parse(message.data)
    if (message.event === 'retrieval') {
      const {
        request_id,
        retrieval,
        programs = [],
      } = data as { request_id: string; retrieval: RetrievalResult; programs?: Program[] }
      yield { type: 'retrieval', requestId: request_id, retrieval, programs }
    } else if (message.event === 'answer') {
      const { request_id, answer } = data as { request_id: string; answer: Answer }
      yield { type: 'answer', requestId: request_id, answer }
      return
    } else if (message.event === 'clarify') {
      const { request_id, options } = data as { request_id: string; options: Program[] }
      yield { type: 'clarify', requestId: request_id, options }
      return
    } else if (message.event === 'error') {
      const { status, detail, retryable, request_id } = data as ErrorEventData
      throw new ApiError(status, detail, retryable, request_id)
    }
  }
  throw new ApiError(0, MESSAGES.incomplete, true, requestId)
}

export async function sendFeedback(feedback: FeedbackRequest): Promise<void> {
  const response = await postJson('/feedback', feedback)
  if (!response.ok) throw await errorFromResponse(response)
}
