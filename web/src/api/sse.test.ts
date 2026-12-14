import { describe, expect, it } from 'vitest'

import { parseSse } from './sse'

/** 把字串切成指定的 byte 片段送出，模擬網路把一個事件拆成好幾包。 */
function streamOf(...parts: (string | Uint8Array)[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const part of parts) {
        controller.enqueue(typeof part === 'string' ? encoder.encode(part) : part)
      }
      controller.close()
    },
  })
}

async function collect(stream: ReadableStream<Uint8Array>) {
  const out = []
  for await (const message of parseSse(stream)) out.push(message)
  return out
}

describe('parseSse', () => {
  it('parses consecutive events', async () => {
    const messages = await collect(
      streamOf('event: retrieval\ndata: {"a":1}\n\nevent: answer\ndata: {"b":2}\n\n'),
    )
    expect(messages).toEqual([
      { event: 'retrieval', data: '{"a":1}' },
      { event: 'answer', data: '{"b":2}' },
    ])
  })

  it('reassembles an event split across chunks', async () => {
    const messages = await collect(streamOf('event: ans', 'wer\ndata: {"b"', ':2}\n', '\n'))
    expect(messages).toEqual([{ event: 'answer', data: '{"b":2}' }])
  })

  it('keeps multi-byte characters split across chunks intact', async () => {
    const bytes = new TextEncoder().encode('event: answer\ndata: {"q":"休學"}\n\n')
    const cut = bytes.indexOf(0xe5) + 1 // 切在「休」的 UTF-8 中間
    const messages = await collect(streamOf(bytes.slice(0, cut), bytes.slice(cut)))
    expect(messages).toEqual([{ event: 'answer', data: '{"q":"休學"}' }])
  })

  it('accepts CRLF line endings', async () => {
    const messages = await collect(streamOf('event: error\r\ndata: {}\r\n\r\n'))
    expect(messages).toEqual([{ event: 'error', data: '{}' }])
  })

  it('defaults to "message" and joins multiple data lines', async () => {
    const messages = await collect(streamOf('data: a\ndata: b\n\n'))
    expect(messages).toEqual([{ event: 'message', data: 'a\nb' }])
  })

  it('ignores comments and a trailing incomplete event', async () => {
    const messages = await collect(
      streamOf(': keep-alive\n\nevent: answer\ndata: {}\n\nevent: cut'),
    )
    expect(messages).toEqual([{ event: 'answer', data: '{}' }])
  })
})
