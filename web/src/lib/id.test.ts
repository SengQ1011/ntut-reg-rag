import { afterEach, describe, expect, it, vi } from 'vitest'

import { newId } from './id'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('newId', () => {
  it('gives different ids', () => {
    expect(newId()).not.toBe(newId())
  })

  it('works without crypto.randomUUID', () => {
    const getRandomValues = crypto.getRandomValues.bind(crypto)
    vi.stubGlobal('crypto', { getRandomValues })
    expect(newId()).not.toBe(newId())
  })
})
