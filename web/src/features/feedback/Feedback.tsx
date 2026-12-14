import { useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { Copy, ThumbsDown, ThumbsUp } from 'lucide-react'

import { sendFeedback } from '@/api/client'
import { FEEDBACK_LIMITS, type FeedbackReason, type FeedbackRequest } from '@/api/types'
import { Expandable } from '@/components/Expandable'
import { copyText } from '@/lib/clipboard'
import { prefersReducedMotion } from '@/lib/motion'

/** 原因依回答類型分開：答了的可能答錯、引錯或不該答；拒答的可能其實該答 */
const ANSWERED_REASONS: [FeedbackReason, string][] = [
  ['wrong_answer', '回答內容錯誤'],
  ['wrong_citation', '引用的條文不對'],
  ['should_refuse', '校規沒規定卻硬回答'],
  ['other', '其他'],
]
const REFUSED_REASONS: [FeedbackReason, string][] = [
  ['should_answer', '校規其實有規定，應該要回答'],
  ['other', '其他'],
]

const THANKS_UP = '感謝回饋'
const THANKS_DOWN = '感謝回饋，我們會參考改進'
const SEND_FAILED = '回饋沒有送出，請再試一次'
/** 等展開動畫（styles/motion.css 的 .xw.on）結束，高度確定了才捲得準 */
const EXPAND_MS = 260

interface FeedbackProps {
  /** 被評分那次回答的 X-Request-ID */
  requestId: string
  refused: boolean
  /** 複製鈕要複製的文字 */
  answerText: string
  onToast: (text: string) => void
}

/** 回答卡片下方的動作列：複製、👍、👎。👍 直接送；👎 先問原因（選填）再送。每個回答只收一次。 */
export function Feedback({ requestId, refused, answerText, onToast }: FeedbackProps) {
  const [askingWhy, setAskingWhy] = useState(false)
  const [sending, setSending] = useState(false)
  const [sent, setSent] = useState<FeedbackRequest['rating'] | null>(null)
  const locked = sending || sent !== null
  const formRef = useRef<HTMLDivElement>(null)

  // 最後一則回答的表單會展開在底部輸入框後面，要捲出來
  useEffect(() => {
    if (!askingWhy) return
    const still = prefersReducedMotion()
    const timer = window.setTimeout(
      () =>
        formRef.current?.scrollIntoView({ block: 'nearest', behavior: still ? 'auto' : 'smooth' }),
      still ? 0 : EXPAND_MS,
    )
    return () => window.clearTimeout(timer)
  }, [askingWhy])

  const send = async (request: FeedbackRequest) => {
    setSending(true)
    try {
      await sendFeedback(request)
      setSent(request.rating)
      setAskingWhy(false)
      onToast(request.rating === 'up' ? THANKS_UP : THANKS_DOWN)
    } catch {
      onToast(SEND_FAILED)
    } finally {
      setSending(false)
    }
  }
  const copy = async () => {
    const copied = await copyText(answerText)
    onToast(copied ? '已複製回答' : '沒有複製成功，請手動選取文字')
  }

  return (
    <div className="-mt-3 flex flex-col gap-2 px-1.5">
      <div className="flex items-center gap-2">
        <ActionButton label="複製回答" title="複製" onClick={() => void copy()}>
          <Copy size={16} aria-hidden="true" />
        </ActionButton>
        <ActionButton
          label="有幫助"
          pressed={sent === 'up'}
          disabled={locked}
          onClick={() => void send({ request_id: requestId, rating: 'up' })}
        >
          <ThumbsUp size={16} aria-hidden="true" />
        </ActionButton>
        <ActionButton
          label="沒幫助"
          pressed={askingWhy || sent === 'down'}
          disabled={locked}
          onClick={() => setAskingWhy(!askingWhy)}
        >
          <ThumbsDown size={16} aria-hidden="true" />
        </ActionButton>
      </div>
      {/* 下方留白要大於輸入框的高度，和 App 裡 main 的 padding-bottom 一樣 */}
      {sent === null && (
        <div ref={formRef} className="scroll-mb-[156px] mobile:scroll-mb-[168px]">
          <Expandable open={askingWhy}>
            <WhyForm
              reasons={refused ? REFUSED_REASONS : ANSWERED_REASONS}
              sending={sending}
              onSubmit={(reason, comment) =>
                void send({ request_id: requestId, rating: 'down', reason, comment })
              }
            />
          </Expandable>
        </div>
      )}
    </div>
  )
}

interface ActionButtonProps {
  label: string
  title?: string
  pressed?: boolean
  disabled?: boolean
  onClick: () => void
  children: ReactNode
}

/** 用 aria-disabled 而不是 disabled：送出後焦點才不會跳走。 */
function ActionButton({
  label,
  title = label,
  pressed,
  disabled,
  onClick,
  children,
}: ActionButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      title={title}
      aria-pressed={pressed}
      aria-disabled={disabled}
      onClick={disabled ? undefined : onClick}
      className="act-btn focusable"
    >
      {children}
    </button>
  )
}

interface WhyFormProps {
  reasons: [FeedbackReason, string][]
  sending: boolean
  /** 沒選原因、沒填說明時傳 undefined，送出的 JSON 就不帶這個欄位 */
  onSubmit: (reason: FeedbackReason | undefined, comment: string | undefined) => void
}

function WhyForm({ reasons, sending, onSubmit }: WhyFormProps) {
  const [reason, setReason] = useState<FeedbackReason | undefined>(undefined)
  const [comment, setComment] = useState('')
  const commentId = useId() // 畫面上同時有很多題，id 不能重複

  const submit = (event: FormEvent) => {
    event.preventDefault()
    onSubmit(reason, comment.trim() || undefined)
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-2.5 rounded-xl bg-(--bg-skeleton) p-3.5">
      <fieldset className="flex flex-wrap gap-2">
        <legend className="mb-2 text-[13px] text-(--fg-muted)">哪裡有問題？（選填）</legend>
        {reasons.map(([value, label]) => (
          <button
            key={value}
            type="button"
            aria-pressed={reason === value}
            onClick={() => setReason(reason === value ? undefined : value)}
            className="focusable min-h-11 rounded-full border border-(--border-control) bg-(--bg-surface) px-3.5 text-sm aria-pressed:border-(--border-accent) aria-pressed:bg-(--bg-accent-soft) aria-pressed:font-bold aria-pressed:text-(--fg-accent)"
          >
            {label}
          </button>
        ))}
      </fieldset>
      <label htmlFor={commentId} className="sr-only">
        補充說明（選填）
      </label>
      <textarea
        id={commentId}
        rows={2}
        value={comment}
        maxLength={FEEDBACK_LIMITS.maxCommentChars}
        onChange={(event) => setComment(event.target.value)}
        placeholder="補充說明（選填），例如正確的條文或你期待的答案"
        className="focusable resize-none rounded-lg border border-(--border-control) bg-(--bg-surface) px-2.5 py-2 text-sm placeholder:text-(--fg-muted)"
      />
      <button
        type="submit"
        disabled={sending}
        className="focusable h-11 self-end rounded-[10px] bg-(--bg-accent) px-[18px] text-[15px] font-bold text-(--fg-on-accent) disabled:opacity-60"
      >
        送出回饋
      </button>
    </form>
  )
}
