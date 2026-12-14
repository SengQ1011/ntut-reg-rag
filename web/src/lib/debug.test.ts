import { describe, expect, it } from 'vitest'

import { isDebug } from './debug'

describe('isDebug', () => {
  it.each([
    ['?debug', true],
    ['?debug=1', true],
    ['?q=1&debug', true],
    ['', false],
    ['?q=debug', false],
  ])('%j → %s', (search, expected) => {
    expect(isDebug(search)).toBe(expected)
  })
})
