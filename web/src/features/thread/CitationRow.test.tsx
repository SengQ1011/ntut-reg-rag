import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'

import { fakeRetrieval } from '@/api/fixtures'

import { CitationRow } from './CitationRow'

const chunk = fakeRetrieval.hits[1]!.chunk

describe('CitationRow', () => {
  it('toggles and keeps the collapsed text in the DOM', async () => {
    const user = userEvent.setup()
    render(<CitationRow chunk={chunk} />)
    const row = screen.getByRole('button', { name: /假學則　第28條/ })
    expect(row).toHaveAttribute('aria-expanded', 'false')
    expect(screen.getByText(chunk.text)).toBeInTheDocument()

    await user.click(row)
    expect(row).toHaveAttribute('aria-expanded', 'true')
  })

  it('shows who it applies to, the chapter and the source', () => {
    render(<CitationRow chunk={chunk} defaultOpen />)
    expect(screen.getByText('適用 113學年度起入學')).toBeInTheDocument()
    expect(screen.getByText('第二篇 大學部')).toBeInTheDocument()
    expect(screen.getByText('教務處・最後修正 2024-06-12')).toBeInTheDocument()
    const link = screen.getByRole('link', { name: '開啟原文 ↗' })
    expect(link).toHaveAttribute('href', chunk.source_url)
    expect(link).toHaveAttribute('target', '_blank')
  })

  it('shows only the office when there is no amended date', () => {
    render(<CitationRow chunk={{ ...chunk, amended_date: null }} />)
    expect(screen.getByText('教務處')).toBeInTheDocument()
  })
})
