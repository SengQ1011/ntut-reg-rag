import { describe, expect, it } from 'vitest'

import { scopeLabel } from './programLabel'

describe('scopeLabel', () => {
  it('prefers the manual choice, then what the backend applied', () => {
    expect(scopeLabel('研究所', ['大學部'])).toBe('研究所')
    expect(scopeLabel(undefined, ['研究所', '碩士在職專班'])).toBe('研究所、碩士在職專班')
    expect(scopeLabel(undefined, [])).toBe('各學制都看')
  })

  it('is undefined when nothing is known', () => {
    expect(scopeLabel(undefined, undefined)).toBeUndefined()
  })
})
