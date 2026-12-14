import type { ReactNode } from 'react'

export function SectionTitle({ children }: { children: ReactNode }) {
  return (
    <span className="pb-1 text-[13px] font-bold tracking-[0.08em] text-(--fg-muted)">
      {children}
    </span>
  )
}
