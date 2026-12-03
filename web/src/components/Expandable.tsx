import type { ReactNode } from 'react'
import { ChevronRight } from 'lucide-react'

import { cn } from '@/lib/utils'

/** 展開用的箭頭，展開時轉 90°。 */
export function Chevron({ open }: { open: boolean }) {
  return (
    <ChevronRight
      size={16}
      aria-hidden="true"
      className={cn('chev shrink-0 text-(--fg-muted)', open && 'on')}
    />
  )
}

/** 收合時內容留在 DOM，用高度 0＋visibility 隱藏（樣式在 styles/motion.css 的 .xw）。 */
export function Expandable({
  id,
  open,
  children,
}: {
  id?: string
  open: boolean
  children: ReactNode
}) {
  return (
    <div id={id} className={cn('xw', open && 'on')}>
      <div className="min-h-0 overflow-hidden">{children}</div>
    </div>
  )
}
