import { describe, expect, it, vi } from 'vitest'

import { loadProgram, PROGRAM_KEY, saveProgram } from './preference'

describe('program preference', () => {
  it('is null until one is saved', () => {
    expect(loadProgram()).toBeNull()
    saveProgram('五專部')
    expect(loadProgram()).toBe('五專部')
    saveProgram('全部')
    expect(loadProgram()).toBe('全部')
  })

  it('ignores a value that is not a known program', () => {
    window.localStorage.setItem(PROGRAM_KEY, '火星部')
    expect(loadProgram()).toBeNull()
  })

  it('does not break when localStorage is blocked', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    expect(loadProgram()).toBeNull()
    expect(() => saveProgram('大學部')).not.toThrow()
  })
})
