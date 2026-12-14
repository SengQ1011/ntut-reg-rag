import { describe, expect, it } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import { PROGRAMS, type Answer } from '@/api/types'

import {
  canChoose,
  canRechoose,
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
  event: { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval, programs: [] },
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

describe('historyReducer clarify', () => {
  const clarified = (id: string): HistoryAction => ({
    type: 'event',
    id,
    event: { type: 'clarify', requestId: RID, options: ['大學部', '研究所'] },
  })
  const choose = (id: string, now = 2000): HistoryAction => ({
    type: 'choose',
    id,
    program: '大學部',
    now,
  })

  it('stops at clarify, keeps the retrieval and is not in flight', () => {
    const state = run(ask('a'), retrieved('a'), clarified('a'))
    const turn = state.turns[0]!
    expect(turn.state).toMatchObject({ phase: 'clarify', retrieval: fakeRetrieval })
    expect(canChoose(state.turns, 'a')).toBe(true)
  })

  it('choosing restarts the same turn and remembers the program', () => {
    const state = run(ask('a'), retrieved('a'), clarified('a'), choose('a'))
    const turn = state.turns[0]!
    expect(turn.state).toMatchObject({ phase: 'retrieving', startedAt: 2000 })
    expect(turn.program).toBe('大學部')
    expect(state.turns).toHaveLength(1)
  })

  it('cannot choose on an earlier turn after a new question', () => {
    const state = run(ask('a'), retrieved('a'), clarified('a'), ask('b'))
    expect(phases(state)).toEqual(['clarify', 'retrieving']) // 不是進行中，不會被標成已中止
    expect(canChoose(state.turns, 'a')).toBe(false)
    expect(historyReducer(state, choose('a'))).toBe(state)
  })

  it('rechoose offers every program once the answer is done', () => {
    const answeredState = run(ask('a'), retrieved('a'), clarified('a'), choose('a'), answered('a'))
    expect(canRechoose(answeredState.turns, 'a')).toBe(true)

    const state = historyReducer(answeredState, { type: 'rechoose', id: 'a' })

    const turn = state.turns[0]!
    expect(turn.state).toMatchObject({
      phase: 'clarify',
      options: [...PROGRAMS],
    })
    expect(turn.program).toBeUndefined()
  })

  const answeredWithProgram = [ask('a'), retrieved('a'), clarified('a'), choose('a'), answered('a')]
  const rechoose: HistoryAction = { type: 'rechoose', id: 'a' }

  it.each([
    ['nothing was picked', []],
    ['the new answer is still generating', [choose('a'), retrieved('a')]],
    ['the new answer failed', [choose('a'), failed('a', true)]],
  ])('a new question brings the old answer back when %s', (_label, actions) => {
    const state = run(...answeredWithProgram, rechoose, ...actions, ask('b'))
    const turn = state.turns[0]!
    expect(turn.state).toMatchObject({ phase: 'done', answer: fakeAnswer })
    expect(turn.program).toBe('大學部')
    expect(turn.previous).toBeUndefined()
  })

  it('drops the old answer once the new one is done, also after a retry', () => {
    const state = run(
      ...answeredWithProgram,
      rechoose,
      choose('a'),
      failed('a', true),
      { type: 'retry', id: 'a', now: 3000 },
      answered('a'),
    )
    expect(state.turns[0]?.previous).toBeUndefined()
  })

  it('keeps the old answer when rechoosing again after a failure', () => {
    const state = run(...answeredWithProgram, rechoose, choose('a'), failed('a', false), rechoose)
    expect(state.turns[0]?.previous?.program).toBe('大學部')
  })

  it('cancel puts the old answer back', () => {
    const state = run(...answeredWithProgram, rechoose, { type: 'cancelRechoose', id: 'a' })
    const turn = state.turns[0]!
    expect(turn.state).toMatchObject({ phase: 'done', answer: fakeAnswer })
    expect(turn.program).toBe('大學部')
    expect(turn.previous).toBeUndefined()
  })

  it('has nothing to cancel on the first question about the program', () => {
    const state = run(ask('a'), retrieved('a'), clarified('a'))
    expect(historyReducer(state, { type: 'cancelRechoose', id: 'a' })).toBe(state)
  })

  it('cannot rechoose while generating or before the program is known', () => {
    const generating = run(ask('a'), retrieved('a'), clarified('a'), choose('a'), retrieved('a'))
    expect(canRechoose(generating.turns, 'a')).toBe(false)
    const unknown = run(ask('a'), answered('a'))
    expect(canRechoose(unknown.turns, 'a')).toBe(false)
    expect(historyReducer(unknown, { type: 'rechoose', id: 'a' })).toBe(unknown)
  })

  it('remembers what the backend applied, and lets that turn rechoose', () => {
    const applied: HistoryAction = {
      type: 'event',
      id: 'a',
      event: { type: 'retrieval', requestId: RID, retrieval: fakeRetrieval, programs: ['大學部'] },
    }
    const state = run(ask('a'), applied, answered('a'))
    expect(state.turns[0]?.applied).toEqual(['大學部'])
    expect(canRechoose(state.turns, 'a')).toBe(true)

    const cancelled = [
      { type: 'rechoose', id: 'a' } as const,
      { type: 'cancelRechoose', id: 'a' } as const,
    ].reduce<HistoryState>(historyReducer, state)
    expect(cancelled.turns[0]?.applied).toEqual(['大學部'])
  })

  it('asks for the program before sending anything on first use', () => {
    const state = run({ ...ask('a'), needsProgram: true } as HistoryAction)
    expect(state.turns[0]).toMatchObject({
      setup: true,
      state: { phase: 'clarify', options: [...PROGRAMS] },
    })

    const chosen = historyReducer(state, choose('a'))
    // 第一次選的是記住的學制，不是只給這一題
    expect(chosen.turns[0]?.program).toBeUndefined()
    expect(chosen.turns[0]?.setup).toBeUndefined()
    expect(chosen.turns[0]?.state.phase).toBe('retrieving')
  })
})
