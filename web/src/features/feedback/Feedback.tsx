import { useState, type FormEvent } from 'react'
import { ThumbsDown, ThumbsUp } from 'lucide-react'

import { sendFeedback } from '@/api/client'
import { Button } from '@/components/ui/button'
import { FEEDBACK_LIMITS, type FeedbackReason, type FeedbackRequest } from '@/api/types'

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

type Status = 'idle' | 'sending' | 'sent' | 'error'

interface FeedbackProps {
  /** 被評分那次回答的 X-Request-ID */
  requestId: string
  refused: boolean
}

/** 回答下方的 👍／👎。👍 直接送；👎 先問原因（選填）再送。每個回答只收一次。 */
export function Feedback({ requestId, refused }: FeedbackProps) {
  const [askingWhy, setAskingWhy] = useState(false)
  const [status, setStatus] = useState<Status>('idle')

  const send = async (request: FeedbackRequest) => {
    setStatus('sending')
    try {
      await sendFeedback(request)
      setStatus('sent')
    } catch {
      setStatus('error')
    }
  }

  if (status === 'sent') {
    return <p className="text-sm text-muted-foreground">謝謝你的回饋！</p>
  }
  const sending = status === 'sending'
  return (
    <div className="flex flex-col gap-2 border-t pt-3 text-sm">
      <div className="flex items-center gap-1 text-muted-foreground">
        <span className="mr-1">這個回答有幫助嗎？</span>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label="有幫助"
          disabled={sending}
          onClick={() => void send({ request_id: requestId, rating: 'up' })}
        >
          <ThumbsUp />
        </Button>
        <Button
          variant={askingWhy ? 'secondary' : 'ghost'}
          size="icon-sm"
          aria-label="沒幫助"
          aria-pressed={askingWhy}
          disabled={sending}
          onClick={() => setAskingWhy(true)}
        >
          <ThumbsDown />
        </Button>
      </div>
      {askingWhy && (
        <WhyForm
          reasons={refused ? REFUSED_REASONS : ANSWERED_REASONS}
          sending={sending}
          onSubmit={(reason, comment) =>
            void send({ request_id: requestId, rating: 'down', reason, comment })
          }
        />
      )}
      {status === 'error' && (
        <p role="alert" className="text-amber-700">
          回饋沒有送出，請再試一次
        </p>
      )}
    </div>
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

  const submit = (event: FormEvent) => {
    event.preventDefault()
    onSubmit(reason, comment.trim() || undefined)
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-2 rounded-lg bg-muted/50 p-3">
      <fieldset className="flex flex-wrap gap-2">
        <legend className="mb-2 text-muted-foreground">哪裡有問題？（選填）</legend>
        {reasons.map(([value, label]) => (
          <label
            key={value}
            className="cursor-pointer rounded-full border bg-background px-3 py-1 has-checked:border-primary has-checked:text-primary has-focus-visible:ring-2 has-focus-visible:ring-ring/50"
          >
            <input
              type="radio"
              name="reason"
              value={value}
              checked={reason === value}
              onChange={() => setReason(value)}
              className="sr-only"
            />
            {label}
          </label>
        ))}
      </fieldset>
      <label htmlFor="feedback-comment" className="sr-only">
        補充說明（選填）
      </label>
      <textarea
        id="feedback-comment"
        rows={2}
        value={comment}
        maxLength={FEEDBACK_LIMITS.maxCommentChars}
        onChange={(event) => setComment(event.target.value)}
        placeholder="補充說明（選填），例如正確的條文或你期待的答案"
        className="resize-none rounded-md border bg-background px-2 py-1 outline-none"
      />
      <Button type="submit" size="sm" disabled={sending} className="self-end">
        送出回饋
      </Button>
    </form>
  )
}
