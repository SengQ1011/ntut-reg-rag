import { X } from 'lucide-react'
import { Dialog } from 'radix-ui'

import { cn } from '@/lib/utils'

import type { NavProps } from './QuestionRail'

interface QuestionSheetProps extends NavProps {
  open: boolean
  onClose: () => void
}

/** 手機版的題目清單面板，從底部滑出。 */
export function QuestionSheet({ open, onClose, questions, active, onJump }: QuestionSheetProps) {
  return (
    <Dialog.Root open={open} onOpenChange={(next) => !next && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="scrim" />
        {/* 點題目後膠囊可能已翻回輸入框，焦點留給瀏覽器，不要硬拉回看不到的按鈕 */}
        <Dialog.Content
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => event.preventDefault()}
          className="bottom-sheet flex max-h-[62dvh] flex-col gap-0.5 overflow-y-auto overscroll-contain px-3 pt-2.5 pb-5"
        >
          <span
            aria-hidden="true"
            className="mb-1.5 h-1 w-9 shrink-0 self-center rounded-full bg-(--bg-muted-strong)"
          />
          <div className="mb-1 flex items-center justify-between pl-1">
            <Dialog.Title className="text-[13px] font-bold tracking-[0.06em] text-(--fg-muted)">
              跳到哪一題
            </Dialog.Title>
            <Dialog.Close
              aria-label="關閉題目清單"
              className="focusable flex size-11 items-center justify-center rounded-[10px] text-(--fg-muted) hover:bg-(--bg-hover)"
            >
              <X size={20} aria-hidden="true" />
            </Dialog.Close>
          </div>
          {questions.map((question, index) => (
            <button
              key={index}
              type="button"
              aria-current={index === active ? 'true' : undefined}
              onClick={() => onJump(index)}
              className={cn(
                'focusable flex min-h-12 shrink-0 items-center gap-3 rounded-[10px] px-3 text-left text-[15px]',
                index === active && 'bg-(--bg-accent-soft) font-bold text-(--fg-accent)',
              )}
            >
              <span
                className={cn(
                  'flex size-[22px] shrink-0 items-center justify-center rounded-full border-[1.5px] text-xs font-bold',
                  index === active
                    ? 'border-(--border-accent) bg-(--bg-accent) text-(--fg-on-accent)'
                    : 'border-(--border-strong) text-(--fg-muted)',
                )}
              >
                {index + 1}
              </span>
              <span className="min-w-0 flex-auto truncate">{question}</span>
            </button>
          ))}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
