import { describe, expect, it } from 'vitest'

import { settleStage } from './sheetDrag'

describe('settleStage', () => {
  it.each([
    ['half', -100, 'full'],
    ['half', -20, 'half'],
    ['half', 20, 'half'],
    ['half', 100, 'closed'],
    ['full', -100, 'full'],
    ['full', 20, 'full'],
    ['full', 100, 'half'],
    ['full', 500, 'closed'],
  ] as const)('from %s dragged %i px ends at %s', (from, deltaY, expected) => {
    expect(settleStage(from, deltaY, 800)).toBe(expected)
  })
})
