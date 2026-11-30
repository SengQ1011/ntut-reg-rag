/**
 * 最小的 Server-Sent Events 解析器。
 *
 * 不用瀏覽器的 EventSource：它只能發 GET，我們的 /ask/stream 是 POST。
 * 只處理 event、data 兩個欄位，這是後端（src/regrag/api/stream.py）會送的全部內容。
 */

export interface SseMessage {
  event: string
  data: string
}

const EVENT_SEPARATOR = /\r?\n\r?\n/

function parseBlock(block: string): SseMessage | null {
  let event = 'message'
  const data: string[] = []
  for (const line of block.split(/\r?\n/)) {
    if (line === '' || line.startsWith(':')) continue // 空行或註解（keep-alive）
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    const value = colon === -1 ? '' : line.slice(colon + 1).replace(/^ /, '')
    if (field === 'event') event = value
    else if (field === 'data') data.push(value)
  }
  return data.length > 0 ? { event, data: data.join('\n') } : null
}

export async function* parseSse(stream: ReadableStream<Uint8Array>): AsyncGenerator<SseMessage> {
  const reader = stream.getReader()
  // stream: true 讓被切在兩包之間的中文字（多個 byte）等下一包到了再一起解
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(EVENT_SEPARATOR)
      buffer = blocks.pop() ?? '' // 最後一段可能還沒收完，留到下一包
      for (const block of blocks) {
        const message = parseBlock(block)
        if (message) yield message
      }
    }
  } finally {
    reader.releaseLock()
  }
}
