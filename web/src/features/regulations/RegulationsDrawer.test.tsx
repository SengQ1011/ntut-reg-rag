import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { filterRegulations, type Regulation } from './regulations'
import { RegulationsDrawer } from './RegulationsDrawer'

const regulations: Regulation[] = [
  {
    doc_id: 'fake-xueze',
    title: '假學則',
    source_url: 'https://example.com/fake-xueze.pdf',
    amended_date: '2025-06-01',
  },
  {
    doc_id: 'fake-xuanke',
    title: '假選課辦法',
    source_url: 'https://example.com/fake-xuanke.pdf',
    amended_date: null,
  },
]

function setup(fetchedDate: string | null = '2026-01-02') {
  const onClose = vi.fn()
  render(
    <RegulationsDrawer
      regulations={regulations}
      fetchedDate={fetchedDate}
      opener={document.body}
      onClose={onClose}
    />,
  )
  return { onClose, user: userEvent.setup() }
}

describe('filterRegulations', () => {
  it('keeps everything without a keyword and trims it', () => {
    expect(filterRegulations(regulations, '  ')).toEqual(regulations)
    expect(filterRegulations(regulations, ' 選課 ')).toEqual([regulations[1]])
  })
})

describe('RegulationsDrawer', () => {
  it('shows the count, the fetched date and the links', () => {
    setup()
    expect(screen.getByText('2 部')).toBeInTheDocument()
    expect(screen.getByText('法規抓取日期：2026-01-02')).toBeInTheDocument()
    const [first, second] = screen.getAllByRole('listitem')
    expect(within(first!).getByText('最後修正 2025-06-01')).toBeInTheDocument()
    expect(within(second!).queryByText(/最後修正/)).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: '開啟原文：假學則' })).toHaveAttribute(
      'href',
      'https://example.com/fake-xueze.pdf',
    )
  })

  it('hides the fetched date when unknown', () => {
    setup(null)
    expect(screen.queryByText(/法規抓取日期/)).not.toBeInTheDocument()
  })

  it('explains when nothing matches', async () => {
    const { user } = setup()
    await user.type(screen.getByLabelText('搜尋法規名稱'), '學餐')
    expect(screen.getByText('符合 0 部')).toBeInTheDocument()
    expect(screen.getByText(/找不到名稱含「學餐」的法規/)).toBeInTheDocument()
  })

  describe('on a phone', () => {
    const panel = () => screen.getByRole('dialog')
    const handle = () => screen.getByRole('button', { name: '展開清單' })
    const drag = (target: Element, distance: number) => {
      fireEvent.pointerDown(target, { clientY: 400 })
      fireEvent.pointerMove(target, { clientY: 400 + distance })
      fireEvent.pointerUp(target, { clientY: 400 + distance })
    }
    beforeEach(() => {
      window.matchMedia = () => ({ matches: true }) as unknown as MediaQueryList
    })

    it('toggles the height by tapping the handle', async () => {
      const { user } = setup()
      await user.click(handle())
      expect(handle()).toHaveAttribute('aria-expanded', 'true')
      expect(panel()).toHaveClass('full')
      await user.click(handle())
      expect(panel()).toHaveClass('half')
    })

    it('expands by dragging up and ignores the click that follows', () => {
      setup()
      drag(handle(), -120)
      fireEvent.click(handle())
      expect(panel()).toHaveClass('full')
    })

    it('shrinks, then closes by dragging down', () => {
      const { onClose } = setup()
      drag(handle(), -120)
      drag(screen.getByText('收錄的法規'), 120)
      expect(panel()).toHaveClass('half')
      expect(onClose).not.toHaveBeenCalled()
      drag(screen.getByText('收錄的法規'), 120)
      expect(onClose).toHaveBeenCalledOnce()
    })
  })

  it('does not drag on a desktop', () => {
    const { onClose } = setup()
    const title = screen.getByText('收錄的法規')
    fireEvent.pointerDown(title, { clientY: 400 })
    fireEvent.pointerMove(title, { clientY: 600 })
    fireEvent.pointerUp(title, { clientY: 600 })
    expect(onClose).not.toHaveBeenCalled()
  })

  it('closes with the close button', async () => {
    const { user, onClose } = setup()
    await user.click(screen.getByRole('button', { name: '關閉收錄的法規' }))
    expect(onClose).toHaveBeenCalled()
  })
})
