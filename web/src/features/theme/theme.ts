/** 深色模式的讀寫與套用。index.html 的 <head> 有同邏輯的小段 script，避免重新整理時閃白；改這裡要一起改。 */

export type Theme = 'light' | 'dark'

export const THEME_KEY = 'regrag.theme'

export function readStoredTheme(): Theme | null {
  try {
    const value = window.localStorage.getItem(THEME_KEY)
    return value === 'light' || value === 'dark' ? value : null
  } catch {
    return null // 瀏覽器擋 localStorage 時當作沒存過
  }
}

export function storeTheme(theme: Theme): void {
  try {
    window.localStorage.setItem(THEME_KEY, theme)
  } catch {
    // 存不了就只在這次瀏覽有效
  }
}

/** 存過用存的，沒存過照作業系統。 */
export function resolveTheme(): Theme {
  const system = window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  return readStoredTheme() ?? system
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', theme === 'dark')
}
