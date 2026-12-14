import { describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer } from '@/api/fixtures'

import type { Turn, TurnState } from './historyState'
import { HISTORY_KEY, MAX_SAVED_TURNS, loadHistory, saveHistory } from './storage'

function turn(id: string, state?: TurnState): Turn {
  const asked = { query: `問題${id}`, k: 5 }
  const done: TurnState = { phase: 'done', ...asked, requestId: `rid-${id}`, answer: fakeAnswer }
  return { id, ...asked, restored: false, state: state ?? done }
}

describe('saveHistory / loadHistory', () => {
  it('round-trips done turns and marks them as restored', () => {
    saveHistory([turn('a')])
    expect(loadHistory()).toEqual([{ ...turn('a'), restored: true }])
  })

  it('saves done and running turns, not aborted or failed ones', () => {
    const asked = { query: 'q', k: 5 }
    saveHistory([
      turn('a'),
      turn('b', { phase: 'aborted', ...asked }),
      turn('c', { phase: 'retrieving', ...asked, startedAt: 1 }),
      turn('d', {
        phase: 'error',
        ...asked,
        retrieval: null,
        error: new ApiError(0, 'x', false, null),
      }),
    ])
    expect(loadHistory().map((item) => item.id)).toEqual(['a', 'c'])
  })

  it('restores a running turn as an interrupted error that can be retried', () => {
    const running: Turn = {
      ...turn('a', { phase: 'retrieving', query: '問題a', k: 5, startedAt: 1 }),
      program: '大學部',
    }
    saveHistory([running])
    const [restored] = loadHistory()
    expect(restored).toMatchObject({ id: 'a', query: '問題a', k: 5, program: '大學部' })
    expect(restored?.state).toMatchObject({ phase: 'error', error: { retryable: true } })

    saveHistory([restored!]) // 再整理一次也要在
    expect(loadHistory()).toEqual([restored])
  })

  it('keeps the newest turns when there are too many', () => {
    const many = Array.from({ length: MAX_SAVED_TURNS + 3 }, (_, index) => turn(String(index)))
    saveHistory(many)
    const restored = loadHistory()
    expect(restored).toHaveLength(MAX_SAVED_TURNS)
    expect(restored[0]?.id).toBe('3')
  })

  it('restores a refusal saved before refusal_reason existed (#35)', () => {
    // #31 之前存的拒答沒有 refusal_reason；畫面只看 refused，讀回來不能被當成壞資料丟掉
    const oldRefusal = {
      ...fakeAnswer,
      answer: '查無相關規定。',
      citations: [],
      refused: true,
    }
    const saved = [{ id: 'a', query: '問題a', k: 5, requestId: 'rid-a', answer: oldRefusal }]
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(saved))
    const [restored] = loadHistory()
    expect(restored?.state).toMatchObject({ phase: 'done', answer: { refused: true } })
    expect(restored?.state.phase === 'done' && restored.state.answer.refusal_reason).toBeUndefined()
  })

  it('removes the key when there is nothing to save', () => {
    saveHistory([turn('a')])
    saveHistory([])
    expect(window.localStorage.getItem(HISTORY_KEY)).toBeNull()
  })

  it.each([
    ['broken JSON', '{oops'],
    ['not a list', '{"id":"a"}'],
    ['missing answer', JSON.stringify([{ id: 'a', query: 'q', k: 5, requestId: 'r' }])],
    [
      'one bad turn among good ones',
      JSON.stringify([
        { id: 'a', query: 'q', k: 5, requestId: 'r', answer: fakeAnswer },
        { id: 'b', query: 'q', k: 5, requestId: 'r', answer: { ...fakeAnswer, citations: null } },
      ]),
    ],
  ])('drops everything: %s', (_, raw) => {
    window.localStorage.setItem(HISTORY_KEY, raw)
    expect(loadHistory()).toEqual([])
    expect(window.localStorage.getItem(HISTORY_KEY)).toBeNull()
  })

  it('does not break when localStorage throws', () => {
    for (const method of ['getItem', 'setItem', 'removeItem'] as const) {
      vi.spyOn(Storage.prototype, method).mockImplementation(() => {
        throw new Error('blocked')
      })
    }
    expect(loadHistory()).toEqual([])
    expect(() => saveHistory([turn('a')])).not.toThrow()
    expect(() => saveHistory([])).not.toThrow()
  })
})

describe('saveHistory / loadHistory program', () => {
  it('round-trips the chosen and applied programs', () => {
    const chosen: Turn = { ...turn('a'), program: '大學部', applied: ['大學部'] }
    saveHistory([chosen])
    expect(loadHistory()).toEqual([{ ...chosen, restored: true }])
  })

  it('loads turns saved before programs existed', () => {
    saveHistory([turn('a')])
    expect(loadHistory()[0]).not.toHaveProperty('program')
  })

  it('drops everything when program has the wrong shape', () => {
    saveHistory([turn('a')])
    const saved = JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]') as object[]
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify([{ ...saved[0], applied: [1] }]))
    expect(loadHistory()).toEqual([])
  })
})
