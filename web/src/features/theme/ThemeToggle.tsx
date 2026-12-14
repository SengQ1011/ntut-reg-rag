import { Moon, Sun } from 'lucide-react'

import { useTheme } from './useTheme'

const SPOKES = [0, 90, 180, 270]

/** 日月轉輪：每點一次逆時針轉 90°，按鈕只露出轉輪最上面那一格。 */
export function ThemeToggle() {
  const { dark, wheelTurns, toggle } = useTheme()
  return (
    <button
      type="button"
      aria-label="切換深色模式"
      aria-pressed={dark}
      onClick={(event) => toggle(event.currentTarget)}
      className="icon-btn theme-toggle focusable"
    >
      <span
        aria-hidden="true"
        className="theme-wheel"
        style={{ transform: `rotate(${-90 * wheelTurns}deg)` }}
      >
        {SPOKES.map((degree) => {
          const Icon = degree % 180 === 0 ? Sun : Moon
          return (
            <span
              key={degree}
              className="theme-spoke"
              style={{ transform: `rotate(${degree}deg)` }}
            >
              <Icon size={20} aria-hidden="true" />
            </span>
          )
        })}
      </span>
    </button>
  )
}
