import { AskForm } from '@/features/ask/AskForm'
import { AskResult } from '@/features/ask/AskResult'
import { useAsk } from '@/features/ask/useAsk'

/** debug：顯示 k 值、檢索分數、模型與 request ID 等開發用資訊（見 lib/debug.ts） */
export default function App({ debug = false }: { debug?: boolean }) {
  const { state, ask, retry } = useAsk()

  return (
    <div className="mx-auto flex min-h-svh max-w-3xl flex-col gap-6 px-6 pt-6">
      <header>
        <h1 className="text-2xl font-bold">北科校規問答</h1>
        <p className="text-sm text-muted-foreground">
          依據教務處公告法規回答・每題獨立查詢，不會記得上一題
        </p>
      </header>
      <main className="flex flex-1 flex-col gap-6">
        <AskResult state={state} onRetry={retry} debug={debug} />
      </main>
      {/* 回答變長時輸入框仍固定在畫面底部；底色蓋住捲到後面的內容 */}
      <footer className="sticky bottom-0 flex flex-col gap-2 bg-background pb-6">
        <AskForm onAsk={(query, k) => void ask(query, k)} showK={debug} />
        <p className="text-center text-xs text-muted-foreground">
          回答由 AI 產生，僅供參考，請以原文條文為準。
        </p>
      </footer>
    </div>
  )
}
