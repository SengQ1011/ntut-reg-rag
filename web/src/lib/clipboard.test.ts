import { afterEach, describe, expect, it, vi } from 'vitest'

import { copyText } from './clipboard'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('copyText', () => {
  it('copies the text', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { clipboard: { writeText } })
    expect(await copyText('回答')).toBe(true)
    expect(writeText).toHaveBeenCalledWith('回答')
  })

  it('reports failure when the clipboard is unavailable', async () => {
    vi.stubGlobal('navigator', {})
    expect(await copyText('回答')).toBe(false)
  })
})
