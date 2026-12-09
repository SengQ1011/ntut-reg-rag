import type { ReactNode } from 'react'

import { ThemeToggle } from '@/features/theme/ThemeToggle'

import { Logo } from './Logo'

/** 固定標題列：logo、名稱、動作按鈕（children）、深色模式。 */
export function Header({ children }: { children?: ReactNode }) {
  return (
    <header className="shrink-0 border-b border-(--border-card) bg-(--bg-surface)">
      <div className="mx-auto flex max-w-[1040px] items-center gap-3.5 px-8 py-4 mobile:gap-2 mobile:px-4 mobile:py-3">
        <Logo className="size-10 shrink-0 mobile:size-8" />
        <span className="grow font-serif text-[22px] font-bold tracking-[0.04em] mobile:text-lg">
          北科校規問答
        </span>
        {children}
        <ThemeToggle />
      </div>
    </header>
  )
}
