import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

/** 輸入框上方的深色膠囊；一直留在 DOM，用 on 控制淡入淡出，報讀軟體才唸得到。 */
export function Toast({ on, children }: { on: boolean; children: ReactNode }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={cn(
        'toast pointer-events-none bg-(--bg-inverse) px-4 py-2.5 text-sm whitespace-nowrap text-(--fg-on-accent)',
        on && 'on',
      )}
    >
      {children}
    </div>
  )
}

/** 清除後的「已清除紀錄」與復原按鈕。 */
export function UndoToast({ on, onUndo }: { on: boolean; onUndo: () => void }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className={cn(
        'toast flex items-center gap-1 bg-(--bg-inverse) py-1 pr-1 pl-[18px] text-sm whitespace-nowrap text-(--fg-on-accent)',
        on && 'on',
      )}
    >
      {on && (
        <>
          已清除紀錄
          <button
            type="button"
            onClick={onUndo}
            className="focusable min-h-11 rounded-full px-3.5 font-bold text-(--fg-on-inverse-accent)"
          >
            復原
          </button>
        </>
      )}
    </div>
  )
}
