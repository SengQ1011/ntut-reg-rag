import { Logo } from '@/components/Logo'

/** dev set 原文，順序固定：dev-003、dev-022、dev-012 */
const EXAMPLES = [
  '學生最多可以休學幾年？',
  '如果我想同時念兩個專業，可以申請雙主修嗎？',
  '學生補發學生證需要繳交多少費用？',
]

/** 空白頁；第一次進來和清除後是同一個。 */
export function Hero({ onAsk }: { onAsk: (query: string) => void }) {
  return (
    <div className="hero flex flex-col items-center gap-[18px] pt-[72px] text-center mobile:gap-3.5 mobile:pt-8">
      <Logo className="size-16 mobile:size-[52px]" />
      <h1 className="font-serif text-[34px] font-bold tracking-[0.06em] mobile:text-[28px]">
        北科校規問答
      </h1>
      <p className="max-w-[520px] text-[17px] leading-[1.9] text-(--fg-body) mobile:text-base mobile:leading-[1.9]">
        用日常說法問就可以。只依據已收錄的北科校規回答，每個回答都附原文出處。
      </p>
      <div className="mt-2.5 flex flex-col items-center gap-2.5">
        <span className="text-[13px] font-bold tracking-[0.08em] text-(--fg-muted)">試試看</span>
        <div className="flex flex-wrap justify-center gap-2.5">
          {EXAMPLES.map((query) => (
            <button
              key={query}
              type="button"
              onClick={() => onAsk(query)}
              className="focusable min-h-11 rounded-full border border-(--border-control) bg-(--bg-surface) px-[18px] text-[15px] hover:border-(--border-accent) hover:text-(--fg-accent)"
            >
              {query}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
