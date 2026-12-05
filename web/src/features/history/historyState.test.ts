import { describe, expect, it } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import type { Answer } from '@/api/types'

import {
  canRetry,
  historyReducer,
  initialHistory,
  type HistoryAction,
  type HistoryState,
} from './historyState'

const RID = 'rid'
const ask = (id: string, now = 1000): HistoryAction => ({
  type: 'ask',
  id,
  query: `問題${id}`,
  k: 5,
  now,
})
const retrieved = (id: string): HistoryAction => ({
  type: 'event',
  id,
  event: { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval },
})
const answered = (id: string, answer: Answer = fakeAnswer): HistoryAction => ({
  type: 'event',
  id,
  event: { type: 'answer', requestId: RID, answer },
})
const failed = (id: string, retryable: boolean): HistoryAction => ({
  type: 'fail',
  id,
  error: new ApiError(502, '格式有誤', retryable, RID),
})
const run = (...actions: HistoryAction[]): HistoryState =>
  actions.reduce(historyReducer, initialHistory())
const phases = (state: HistoryState) => state.turns.map((turn) => turn.state.phase)
const ids = (state: HistoryState) => state.turns.map((turn) => turn.id)

describe('ask', () => {
  it('appends turns in order', () => {
    const state = run(ask('a'), answered('a'), ask('b'))
    expect(ids(state)).toEqual(['a', 'b'])
    expect(phases(state)).toEqual(['done', 'retrieving'])
  })

  it('aborts the running turn and keeps it in the list', () => {
    const state = run(ask('a'), retrieved('a'), ask('b'))
    expect(phases(state)).toEqual(['aborted', 'retrieving'])
    expect(state.turns[0]?.state).toEqual({ phase: 'aborted', query: '問題a', k: 5 })
  })

  it('ignores late events of an aborted turn', () => {
    const before = run(ask('a'), ask('b'))
    expect(historyReducer(before, answered('a'))).toBe(before)
    expect(historyReducer(before, failed('a', true))).toBe(before)
  })

  it('does not mutate the previous state', () => {
    const before = run(ask('a'))
    const snapshot = structuredClone(before)
    historyReducer(before, ask('b'))
    historyReducer(before, answered('a'))
    expect(before).toEqual(snapshot)
  })
})

describe('retry', () => {
  it('replaces only the last turn, in place', () => {
    const before = run(ask('a'), answered('a'), ask('b'), failed('b', true))
    const state = historyReducer(before, { type: 'retry', id: 'b', now: 2000 })
    expect(ids(state)).toEqual(['a', 'b'])
    expect(state.turns[0]).toBe(before.turns[0])
    expect(state.turns[1]?.state).toMatchObject({ phase: 'retrieving', startedAt: 2000 })
  })

  it('is refused for non-retryable errors and for earlier turns', () => {
    const fatal = run(ask('a'), failed('a', false))
    expect(canRetry(fatal.turns, 'a')).toBe(false)
    expect(historyReducer(fatal, { type: 'retry', id: 'a', now: 1 })).toBe(fatal)

    const earlier = run(ask('a'), failed('a', true), ask('b'), answered('b'))
    expect(canRetry(earlier.turns, 'a')).toBe(false)
    expect(historyReducer(earlier, { type: 'retry', id: 'a', now: 1 })).toBe(earlier)
  })
})

describe('clear and undo', () => {
  it('clears, then brings everything back', () => {
    const before = run(ask('a'), answered('a'))
    const cleared = historyReducer(before, { type: 'clear' })
    expect(cleared.turns).toEqual([])
    expect(historyReducer(cleared, { type: 'undo' }).turns).toEqual(before.turns)
  })

  it('cannot clear while a turn is running or when the list is empty', () => {
    const running = run(ask('a'), retrieved('a'))
    expect(historyReducer(running, { type: 'clear' })).toBe(running)
    const empty = initialHistory()
    expect(historyReducer(empty, { type: 'clear' })).toBe(empty)
  })

  it('cannot undo after the clear took effect', () => {
    const state = run(ask('a'), answered('a'), { type: 'clear' }, { type: 'commitClear' })
    expect(historyReducer(state, { type: 'undo' })).toBe(state)
  })

  it('a new question makes the clear take effect and becomes the first turn', () => {
    const state = run(ask('a'), answered('a'), { type: 'clear' }, ask('b'))
    expect(ids(state)).toEqual(['b'])
    expect(state.cleared).toBeNull()
  })
})

describe('expandedTurnId', () => {
  it('is the first answered turn and never moves', () => {
    const refusal: Answer = { ...fakeAnswer, refused: true, citations: [] }
    const state = run(ask('a'), answered('a', refusal), ask('b'), answered('b'))
    expect(state.expandedTurnId).toBe('b')
    const later = [{ type: 'clear' } as const, ask('c'), answered('c')].reduce<HistoryState>(
      historyReducer,
      state,
    )
    expect(later.expandedTurnId).toBe('b')
  })
})
