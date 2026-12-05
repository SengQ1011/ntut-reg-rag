import { describe, expect, it } from 'vitest'

import { activeTurnIndex } from './activeTurn'

const metrics = (scrollTop: number) => ({
  tops: [40, 600, 1200],
  scrollTop,
  clientHeight: 500,
  scrollHeight: 1800,
})

describe('activeTurnIndex', () => {
  it.each([
    [0, 0],
    [424, 0], // 600 - 424 = 176 > 175
    [425, 1],
    [1025, 2],
    [1296, 2],
  ])('scrollTop %i → turn %i', (scrollTop, expected) => {
    expect(activeTurnIndex(metrics(scrollTop))).toBe(expected)
  })

  it('is the last turn at the bottom even when its top is below the line', () => {
    const short = { tops: [40, 300, 560], scrollTop: 96, clientHeight: 600, scrollHeight: 700 }
    expect(activeTurnIndex(short)).toBe(2)
    expect(activeTurnIndex({ ...short, scrollTop: 90 })).toBe(1)
  })

  it('is 0 without turns', () => {
    expect(activeTurnIndex({ tops: [], scrollTop: 0, clientHeight: 500, scrollHeight: 500 })).toBe(
      0,
    )
  })
})
