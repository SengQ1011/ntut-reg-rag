import { describe, expect, it } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'

import { askReducer, initialAskState, type AskState } from './askState'

const RID = 'rid'
const start = { type: 'start', query: '休學', k: 5, now: 1000 } as const

describe('askReducer', () => {
  it('start → retrieving, keeping the query and k', () => {
    expect(askReducer(initialAskState, start)).toEqual({
      phase: 'retrieving',
      query: '休學',
      k: 5,
      startedAt: 1000,
    })
  })

  it('retrieval event → generating with the hits', () => {
    const state = askReducer(askReducer(initialAskState, start), {
      type: 'event',
      event: { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval, programs: [] },
    })
    expect(state).toMatchObject({ phase: 'generating', requestId: RID, retrieval: fakeRetrieval })
  })

  it('answer event → done', () => {
    const generating: AskState = {
      phase: 'generating',
      query: '休學',
      k: 5,
      startedAt: 1000,
      requestId: RID,
      retrieval: fakeRetrieval,
    }
    const state = askReducer(generating, {
      type: 'event',
      event: { type: 'answer', requestId: RID, answer: fakeAnswer },
    })
    expect(state).toEqual({
      phase: 'done',
      query: '休學',
      k: 5,
      requestId: RID,
      answer: fakeAnswer,
    })
  })

  it('fail keeps the retrieval that already arrived', () => {
    const generating: AskState = {
      phase: 'generating',
      query: '休學',
      k: 5,
      startedAt: 1000,
      requestId: RID,
      retrieval: fakeRetrieval,
    }
    const error = new ApiError(502, '格式有誤', true, RID)
    expect(askReducer(generating, { type: 'fail', error })).toEqual({
      phase: 'error',
      query: '休學',
      k: 5,
      retrieval: fakeRetrieval,
      error,
    })
  })

  it('fail before any retrieval has no hits', () => {
    const error = new ApiError(0, '無法連線', false, null)
    const state = askReducer(askReducer(initialAskState, start), { type: 'fail', error })
    expect(state).toMatchObject({ phase: 'error', retrieval: null })
  })

  it('ignores stream events when nothing is in flight', () => {
    const event = { type: 'answer', requestId: RID, answer: fakeAnswer } as const
    expect(askReducer(initialAskState, { type: 'event', event })).toBe(initialAskState)
  })

  it('does not mutate the previous state', () => {
    const before = askReducer(initialAskState, start)
    const snapshot = structuredClone(before)
    askReducer(before, {
      type: 'event',
      event: { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval, programs: [] },
    })
    expect(before).toEqual(snapshot)
  })
})
