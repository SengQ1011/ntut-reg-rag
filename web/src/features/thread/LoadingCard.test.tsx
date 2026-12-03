import { act, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { fakeRetrieval } from '@/api/fixtures'

import { LoadingCard } from './LoadingCard'

afterEach(() => {
  vi.useRealTimers()
})

describe('LoadingCard', () => {
  it('first stage: finding clauses', () => {
    render(<LoadingCard startedAt={Date.now()} retrieval={null} />)
    expect(screen.getByRole('status')).toHaveTextContent('正在找相關條文…')
    expect(screen.queryByText(/檢索完成/)).not.toBeInTheDocument()
  })

  it('second stage: counts seconds and lists the collapsed hits', () => {
    vi.useFakeTimers()
    render(<LoadingCard startedAt={Date.now() - 4000} retrieval={fakeRetrieval} />)
    expect(screen.getByText('檢索完成，找到 2 條相關條文')).toBeInTheDocument()
    expect(screen.getByText('已等 4 秒')).toBeInTheDocument()
    act(() => vi.advanceTimersByTime(2000))
    expect(screen.getByText('已等 6 秒')).toBeInTheDocument()
    for (const row of screen.getAllByRole('button')) {
      expect(row).toHaveAttribute('aria-expanded', 'false')
    }
  })
})
