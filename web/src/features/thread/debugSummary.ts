import type { Answer } from '@/api/types'

export function debugSummary(answer: Answer, requestId: string): string {
  return `${answer.model}・${(answer.latency_ms / 1000).toFixed(1)} 秒・ID ${requestId}`
}
