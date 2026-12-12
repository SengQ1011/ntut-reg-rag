import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { fakeAnswer } from '@/api/fixtures'
import type { Turn } from '@/features/history/historyState'

import { ClarifyCard } from './ClarifyCard'
import { ThreadTurn } from './ThreadTurn'

describe('ClarifyCard', () => {
  it('lists the options plus 各學制都看 and reports the choice', async () => {
    const onChoose = vi.fn()
    render(<ClarifyCard options={['大學部', '研究所']} onChoose={onChoose} retrieval={null} />)

    const group = screen.getByRole('group', { name: '選擇學制' })
    expect(group).toHaveTextContent('大學部研究所各學制都看')
    await userEvent.click(screen.getByRole('button', { name: '各學制都看' }))
    expect(onChoose).toHaveBeenCalledWith('全部')
  })

  it('offers 取消 only when there is an old answer to go back to', async () => {
    const onCancel = vi.fn()
    const props = { options: ['大學部' as const], onChoose: () => {}, retrieval: null }
    const { rerender } = render(<ClarifyCard {...props} />)
    expect(screen.queryByRole('button', { name: '取消' })).not.toBeInTheDocument()

    rerender(<ClarifyCard {...props} onCancel={onCancel} />)
    await userEvent.click(screen.getByRole('button', { name: '取消' }))
    expect(onCancel).toHaveBeenCalled()
  })

  it.each([
    ['setup', '你是哪個學制？', /只需要選一次/],
    ['ambiguous', '各學制的規定不同，你是哪個學制？', /只看該學制/],
    ['rechoose', '這題要看哪個學制？', /只影響這一題/],
  ] as const)('explains the %s case', (kind, title, note) => {
    render(<ClarifyCard kind={kind} options={['大學部']} onChoose={() => {}} retrieval={null} />)
    expect(screen.getByText(title)).toBeInTheDocument()
    expect(screen.getByText(note)).toBeInTheDocument()
  })

  it('shows no buttons once a new question was sent', () => {
    render(<ClarifyCard options={['大學部']} retrieval={null} />)
    expect(screen.queryByRole('button')).not.toBeInTheDocument()
    expect(screen.getByText(/這題沒有選學制/)).toBeInTheDocument()
  })
})

describe('ThreadTurn program line', () => {
  const done: Turn = {
    id: 'fake-turn',
    query: '學分',
    k: 5,
    restored: false,
    program: '全部',
    state: { phase: 'done', query: '學分', k: 5, requestId: 'rid', answer: fakeAnswer },
  }
  const props = { index: 0, expandFirst: false, onToast: () => {} }

  it('shows the chosen program and lets the last turn rechoose', async () => {
    const onRechoose = vi.fn()
    render(<ThreadTurn turn={done} onRechoose={onRechoose} {...props} />)

    expect(screen.getByText(/學制：各學制都看/)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: '重新選' }))
    expect(onRechoose).toHaveBeenCalled()
  })

  it('keeps the old answer under the buttons while rechoosing', () => {
    const { rerender } = render(<ThreadTurn turn={done} {...props} />)
    const answer = screen.getByText(fakeAnswer.answer)
    const rechoosing: Turn = {
      ...done,
      program: undefined,
      previous: {
        state: done.state as Extract<Turn['state'], { phase: 'done' }>,
        program: '全部',
        applied: [],
      },
      state: {
        phase: 'clarify',
        query: '學分',
        k: 5,
        retrieval: null,
        options: ['大學部'],
      },
    }

    rerender(<ThreadTurn turn={rechoosing} onChoose={() => {}} {...props} />)

    expect(screen.getByRole('group', { name: '選擇學制' })).toBeInTheDocument()
    expect(screen.getByText('原本的回答（學制：各學制都看）')).toBeInTheDocument()
    // 同一個節點：沒有重新建立，回饋和展開狀態才留得住
    expect(screen.getByText(fakeAnswer.answer)).toBe(answer)
  })

  it('has no program line for turns that were never asked', () => {
    const { program: _program, ...plain } = done
    render(<ThreadTurn turn={plain} {...props} />)
    expect(screen.queryByText(/學制：/)).not.toBeInTheDocument()
  })
})
