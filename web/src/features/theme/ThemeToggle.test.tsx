import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { THEME_KEY, resolveTheme } from './theme'
import { ThemeToggle } from './ThemeToggle'

const isDark = () => document.documentElement.classList.contains('dark')

describe('ThemeToggle', () => {
  it('toggles the dark class on <html> and remembers the choice', async () => {
    const user = userEvent.setup()
    render(<ThemeToggle />)
    const button = screen.getByRole('button', { name: '切換深色模式' })
    expect(button).toHaveAttribute('aria-pressed', 'false')

    await user.click(button)
    expect(isDark()).toBe(true)
    expect(button).toHaveAttribute('aria-pressed', 'true')
    expect(window.localStorage.getItem(THEME_KEY)).toBe('dark')

    await user.click(button)
    expect(isDark()).toBe(false)
    expect(window.localStorage.getItem(THEME_KEY)).toBe('light')
  })

  it('starts from the stored theme', () => {
    window.localStorage.setItem(THEME_KEY, 'dark')
    render(<ThemeToggle />)
    expect(isDark()).toBe(true)
  })
})

describe('resolveTheme', () => {
  it('falls back to the system setting when nothing valid is stored', () => {
    window.localStorage.setItem(THEME_KEY, 'purple')
    window.matchMedia = (query: string) =>
      ({ matches: query.includes('dark') }) as unknown as MediaQueryList
    expect(resolveTheme()).toBe('dark')
  })

  it('does not break when localStorage throws', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    expect(resolveTheme()).toBe('light')
  })
})
