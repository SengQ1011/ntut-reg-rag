import { useEffect, useRef, useState } from 'react'
import { Search, X } from 'lucide-react'
import { Dialog } from 'radix-ui'

import { cn } from '@/lib/utils'

import { filterRegulations, type Regulation } from './regulations'
import { useSheetDrag } from './useSheetDrag'

interface RegulationsDrawerProps {
  regulations: Regulation[]
  fetchedDate: string | null
  /** 打開它的按鈕，關閉時焦點回到這裡；null 代表關著 */
  opener: HTMLElement | null
  onClose: () => void
}

/** 收錄的法規：桌機是右側抽屜，手機是底部面板（同一份內容，CSS 換位置；手機可以拉高）。 */
export function RegulationsDrawer({ opener, onClose, ...content }: RegulationsDrawerProps) {
  const sheet = useSheetDrag(onClose)
  // 關閉時 opener 已經是 null，另外留著好把焦點還回去
  const openerRef = useRef<HTMLElement | null>(null)
  useEffect(() => {
    if (opener) openerRef.current = opener
  }, [opener])

  return (
    <Dialog.Root open={opener !== null} onOpenChange={(open) => !open && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="scrim" />
        <Dialog.Content
          ref={sheet.panelRef}
          style={sheet.style}
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            event.preventDefault()
            openerRef.current?.focus()
            sheet.reset()
          }}
          className={cn('side-drawer', sheet.stage, sheet.dragging && 'dragging')}
        >
          <DrawerContent {...content} sheet={sheet} />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

function DrawerContent({
  regulations,
  fetchedDate,
  sheet,
}: Pick<RegulationsDrawerProps, 'regulations' | 'fetchedDate'> & {
  sheet: ReturnType<typeof useSheetDrag>
}) {
  const [search, setSearch] = useState('')
  const keyword = search.trim()
  const shown = filterRegulations(regulations, search)
  return (
    <>
      <div className="flex shrink-0 flex-col gap-3 border-b border-(--border-section) px-6 pt-5 pb-3.5 mobile:px-[18px] mobile:pt-0">
        <div
          {...sheet.zoneProps}
          className="flex flex-col gap-3 mobile:touch-none mobile:gap-0 mobile:select-none"
        >
          <SheetHandle expanded={sheet.stage === 'full'} onClick={sheet.toggle} />
          <div className="flex items-center gap-2">
            <div className="flex grow items-baseline gap-2.5">
              <Dialog.Title className="font-serif text-xl font-bold tracking-[0.04em]">
                收錄的法規
              </Dialog.Title>
              <span aria-live="polite" className="text-sm font-medium text-(--fg-muted)">
                {keyword ? `符合 ${shown.length} 部` : `${regulations.length} 部`}
              </span>
            </div>
            <Dialog.Close
              aria-label="關閉收錄的法規"
              className="focusable flex size-11 shrink-0 items-center justify-center rounded-[10px] text-(--fg-muted) hover:bg-(--bg-hover) hover:text-(--fg-default)"
            >
              <X size={20} aria-hidden="true" />
            </Dialog.Close>
          </div>
          {fetchedDate && (
            <p className="text-[13px] text-(--fg-muted)">法規抓取日期：{fetchedDate}</p>
          )}
        </div>
        <div className="drawer-search flex min-h-11 items-center gap-2 rounded-[10px] border border-(--border-control) bg-(--bg-surface) px-3">
          <Search size={18} aria-hidden="true" className="shrink-0 text-(--fg-muted)" />
          <input
            type="search"
            aria-label="搜尋法規名稱"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="搜尋法規名稱，例如「選課」"
            className="min-w-0 flex-auto bg-transparent py-2.5 text-base outline-none placeholder:text-(--fg-muted)"
          />
        </div>
      </div>
      <div className="sheet-list min-h-0 flex-auto overflow-y-auto overscroll-contain px-6 pb-6 mobile:px-[18px]">
        {shown.length === 0 && (
          <p className="mt-5 text-[15px] leading-[1.8] text-(--fg-body)">
            找不到名稱含「{keyword}」的法規。
            <br />
            試試別的關鍵字，例如「學分」「畢業」「休學」。
          </p>
        )}
        <ul>
          {shown.map((regulation) => (
            <RegulationRow key={regulation.doc_id} regulation={regulation} />
          ))}
        </ul>
      </div>
    </>
  )
}

/** 只有手機看得到。可以拖，也可以點（鍵盤、報讀軟體用點的）。 */
function SheetHandle({ expanded, onClick }: { expanded: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      data-sheet-handle
      aria-label="展開清單"
      aria-expanded={expanded}
      onClick={onClick}
      className="group hidden h-11 w-full shrink-0 items-center justify-center outline-none mobile:-mb-2 mobile:flex"
    >
      <span
        aria-hidden="true"
        className="h-1 w-9 rounded-full bg-(--bg-muted-strong) outline-offset-4 outline-(--focus-ring) group-focus-visible:outline-2"
      />
    </button>
  )
}

function RegulationRow({ regulation }: { regulation: Regulation }) {
  const { title, amended_date: amendedDate, source_url: sourceUrl } = regulation
  return (
    <li className="flex items-start gap-3 border-b border-(--border-row) py-3">
      <div className="flex min-w-0 flex-auto flex-col gap-0.5">
        <span
          title={title}
          className="line-clamp-2 text-[15px] leading-[1.55] font-medium wrap-anywhere"
        >
          {title}
        </span>
        {amendedDate && (
          <span className="text-[13px] text-(--fg-muted)">最後修正 {amendedDate}</span>
        )}
      </div>
      <a
        href={sourceUrl}
        target="_blank"
        rel="noreferrer"
        aria-label={`開啟原文：${title}`}
        className="open-link focusable -mt-1.5"
      >
        原文 ↗
      </a>
    </li>
  )
}
