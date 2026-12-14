/**
 * 測試與開發用的假資料。chunk_id／doc_id 一律以 fake- 開頭（AGENTS.md 規定），不是真實條文。
 */
import type { Answer, Chunk, RetrievalResult } from './types'

const fakeChunk = (n: number, overrides: Partial<Chunk> = {}): Chunk => ({
  chunk_id: `fake-xueze#art${n}`,
  doc_id: 'fake-xueze',
  doc_title: '假學則',
  article_no: `第${n}條`,
  text: `這是假學則第${n}條的條文內容。`,
  source_url: 'https://example.com/fake-xueze.pdf',
  office: '教務處',
  amended_date: '2024-06-12',
  applies_to: null,
  raw_sha256: 'fake-sha256',
  chapter: null,
  refs: [],
  ...overrides,
})

export const fakeRetrieval: RetrievalResult = {
  query: '休學最多可以休幾年？',
  retriever: 'bm25',
  latency_ms: 14,
  hits: [
    { chunk_id: 'fake-xueze#art3', score: 18.42, rank: 1, chunk: fakeChunk(3) },
    {
      chunk_id: 'fake-xueze#art28',
      score: 15.07,
      rank: 2,
      chunk: fakeChunk(28, { applies_to: '113學年度起入學', chapter: '第二篇 大學部' }),
    },
  ],
}

export const fakeAnswer: Answer = {
  query: '休學最多可以休幾年？',
  answer: '依假學則第3條，休學累計以二學年為限。',
  citations: [
    {
      chunk_id: 'fake-xueze#art3',
      doc_title: '假學則',
      article_no: '第3條',
      source_url: 'https://example.com/fake-xueze.pdf',
    },
  ],
  refused: false,
  model: 'fake-llm',
  retrieval: fakeRetrieval,
  latency_ms: 6200,
}

/** #31 之前存的拒答：沒有 refusal_reason（讀舊資料的相容測試用）。 */
export const fakeOldRefusal: Answer = {
  ...fakeAnswer,
  answer: '查無相關規定。',
  citations: [],
  refused: true,
}
