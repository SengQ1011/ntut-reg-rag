import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { ApiError } from '@/api/client'
import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import type { Answer } from '@/api/types'

import { AnswerCard } from './AnswerCard'
import { ErrorCard } from './ErrorCard'
import { RefusedCard } from './RefusedCard'

const RID = 'rid'
const refusal: Answer = { ...fakeAnswer, refused: true, citations: [], answer: '查無規定。' }

describe('AnswerCard', () => {
  it('splits cited and uncited hits, and skips citations that were not retrieved', () => {
    const missing = { ...fakeAnswer.citations[0]!, chunk_id: 'fake-missing#art1' }
    const answer = { ...fakeAnswer, citations: [missing, ...fakeAnswer.citations] }
    render(<AnswerCard answer={answer} requestId={RID} expandFirst />)
    expect(screen.getByRole('button', { name: /假學則　第3條/ })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
    expect(screen.getByRole('button', { name: /其他相關條文/ })).toHaveTextContent('1 條')
  })

  it('hides the related group when everything is cited', () => {
    const retrieval = { ...fakeRetrieval, hits: fakeRetrieval.hits.slice(0, 1) }
    render(<AnswerCard answer={{ ...fakeAnswer, retrieval }} requestId={RID} expandFirst={false} />)
    expect(screen.queryByText('其他相關條文')).not.toBeInTheDocument()
  })
})

describe('RefusedCard', () => {
  it('shows the refusal, all hits collapsed, and opens the regulations', async () => {
    const onShow = vi.fn()
    render(<RefusedCard answer={refusal} requestId={RID} onShowRegulations={onShow} />)
    expect(screen.getByText('校規中查無相關規定')).toBeInTheDocument()
    expect(screen.getByText('查無規定。')).toBeInTheDocument()
    const group = screen.getByRole('button', { name: /檢索到的條文/ })
    expect(group).toHaveTextContent('2 條・模型判斷無法據此回答')
    expect(group).toHaveAttribute('aria-expanded', 'false')

    const opener = screen.getByRole('button', { name: '查看收錄的法規' })
    await userEvent.setup().click(opener)
    expect(onShow).toHaveBeenCalledWith(opener)
  })
})

describe('ErrorCard', () => {
  const error = new ApiError(502, '模型回答格式有誤，請再試一次', true, RID)

  it('shows the detail, the hits found so far and the request id', () => {
    render(<ErrorCard error={error} retrieval={fakeRetrieval} />)
    expect(screen.getByRole('alert')).toHaveTextContent('模型回答格式有誤，請再試一次')
    expect(screen.getByText('檢索有完成，可以先看這 2 條')).toBeInTheDocument()
    expect(screen.getByText(`回報問題時請附上 ID：${RID}`)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '重試' })).not.toBeInTheDocument()
  })

  it('offers retry only when given', async () => {
    const onRetry = vi.fn()
    const offline = new ApiError(0, '無法連線', false, null)
    render(<ErrorCard error={offline} retrieval={null} onRetry={onRetry} />)
    await userEvent.setup().click(screen.getByRole('button', { name: '重試' }))
    expect(onRetry).toHaveBeenCalled()
    expect(screen.queryByText(/回報問題/)).not.toBeInTheDocument()
  })
})
