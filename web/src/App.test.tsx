import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { fakeAnswer, fakeRetrieval } from '@/api/fixtures'
import type { Answer } from '@/api/types'
import { HISTORY_KEY } from '@/features/history/storage'
import { UNDO_MS } from '@/features/history/useHistory'
import { PROGRAM_KEY } from '@/features/program/preference'
import { REGULATIONS } from '@/features/regulations/regulations'

import App from './App'

const RID = '0123456789abcdef0123456789abcdef'
const HEADERS = { 'X-Request-ID': RID }

function sse(...events: [string, unknown][]): string {
  return events
    .map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
    .join('')
}

function answered(text = fakeAnswer.answer, overrides: Partial<Answer> = {}): string {
  return sse(
    ['retrieval', { request_id: RID, retrieval: fakeRetrieval }],
    ['answer', { request_id: RID, answer: { ...fakeAnswer, answer: text, ...overrides } }],
  )
}

function serve(...bodies: (string | ReadableStream)[]) {
  const fetchMock = vi.fn()
  for (const body of bodies) {
    fetchMock.mockResolvedValueOnce(new Response(body, { status: 200, headers: HEADERS }))
  }
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

const pending = () => new ReadableStream() // 連上了但一直沒有資料：停在檢索中

const input = () => screen.getByLabelText('輸入你的校規問題')
const clearButton = () => screen.getByRole('button', { name: /^清除紀錄/ })
const rows = () => screen.getAllByRole('button', { name: /^假學則　第3條/ })
const openStates = () => rows().map((row) => row.getAttribute('aria-expanded'))

async function askAll(...questions: [string, string][]) {
  serve(...questions.map(([, answer]) => answered(answer)))
  const user = userEvent.setup()
  for (const [question, answer] of questions) {
    await user.type(input(), `${question}{Enter}`)
    await screen.findByText(answer)
  }
  return user
}

beforeEach(() => {
  window.localStorage.setItem(PROGRAM_KEY, '全部') // 已經選過學制
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('asking', () => {
  it('shows the answer with its citation', async () => {
    const fetchMock = serve(answered())
    const user = userEvent.setup()
    render(<App />)

    await user.type(input(), '  休學最多可以休幾年？{Enter}')

    expect(await screen.findByText(fakeAnswer.answer)).toBeInTheDocument()
    expect(screen.getByText('引用條文')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '有幫助' })).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[0]?.[1].body)).toEqual({
      query: '休學最多可以休幾年？',
      k: 5,
      default_program: '全部',
    })
  })

  it('keeps three questions on screen, in order', async () => {
    render(<App />)
    await askAll(['題一', '答一'], ['題二', '答二'], ['題三', '答三'])
    const sections = document.querySelectorAll('main section')
    expect([...sections].map((section) => section.id)).toEqual(['turn-1', 'turn-2', 'turn-3'])
    for (const [index, text] of ['一', '二', '三'].entries()) {
      expect(sections[index]).toHaveTextContent(`題${text}`)
      expect(sections[index]).toHaveTextContent(`答${text}`)
    }
  })

  it('clears the input and changes the hint after submitting', async () => {
    render(<App />)
    expect(input()).toHaveAttribute('placeholder', expect.stringContaining('例如'))
    await askAll(['題一', '答一'])
    expect(input()).toHaveValue('')
    expect(input()).toHaveAttribute('placeholder', '新問題請寫完整，我不會記得上一題')
    expect(screen.getByRole('button', { name: '送出' })).toBeDisabled()
  })

  it('sends an example question directly', async () => {
    const fetchMock = serve(answered())
    render(<App />)
    await userEvent.setup().click(screen.getByRole('button', { name: '學生最多可以休學幾年？' }))
    await screen.findByText(fakeAnswer.answer)
    expect(JSON.parse(fetchMock.mock.calls[0]?.[1].body).query).toBe('學生最多可以休學幾年？')
  })

  it('does not submit a blank question', async () => {
    const fetchMock = serve()
    render(<App />)
    await userEvent.setup().type(input(), '   {Enter}')
    expect(fetchMock).not.toHaveBeenCalled()
    expect(input()).toHaveValue('   ')
  })

  it('does not submit while an IME is composing', () => {
    const fetchMock = serve()
    render(<App />)
    fireEvent.change(input(), { target: { value: '休學' } })
    fireEvent.keyDown(input(), { key: 'Enter', isComposing: true })
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('marks the running question as aborted when a new one is sent', async () => {
    serve(pending(), answered('答二'))
    const user = userEvent.setup()
    render(<App />)
    await user.type(input(), '題一{Enter}')
    expect(screen.getByText('正在找相關條文…')).toBeInTheDocument()
    await user.type(input(), '題二{Enter}')
    await screen.findByText('答二')
    expect(screen.getByText('已中止：你送出了新問題')).toBeInTheDocument()
  })
})

describe('first use', () => {
  it('asks for the program once and shows it in the header and above the answer', async () => {
    window.localStorage.removeItem(PROGRAM_KEY)
    const fetchMock = serve(
      sse(
        ['retrieval', { request_id: RID, retrieval: fakeRetrieval, programs: ['大學部'] }],
        ['answer', { request_id: RID, answer: fakeAnswer }],
      ),
    )
    const user = userEvent.setup()
    render(<App />)

    await user.type(input(), '休學{Enter}')
    expect(fetchMock).not.toHaveBeenCalled()
    const group = screen.getByRole('group', { name: '選擇學制' })
    await user.click(within(group).getByRole('button', { name: '大學部' }))

    expect(await screen.findByText(fakeAnswer.answer)).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: '我的學制' })).toHaveValue('大學部')
    expect(screen.getByText(/學制：大學部/)).toBeInTheDocument()
  })
})

describe('errors and refusals', () => {
  it('retries the same question in place', async () => {
    const error = {
      request_id: RID,
      status: 502,
      detail: '模型回答格式有誤，請再試一次',
      retryable: true,
    }
    const fetchMock = serve(
      sse(['retrieval', { request_id: RID, retrieval: fakeRetrieval }], ['error', error]),
      answered(),
    )
    const user = userEvent.setup()
    render(<App />)

    await user.type(input(), '休學{Enter}')
    await user.click(await screen.findByRole('button', { name: '重試' }))

    expect(await screen.findByText(fakeAnswer.answer)).toBeInTheDocument()
    expect(fetchMock.mock.calls[1]?.[1].body).toBe(fetchMock.mock.calls[0]?.[1].body)
    expect(document.querySelectorAll('main section')).toHaveLength(1)
  })

  it('shows a refusal', async () => {
    serve(answered('查無規定。', { refused: true, citations: [] }))
    render(<App />)
    await userEvent.setup().type(input(), '學餐{Enter}')
    expect(await screen.findByText('校規中查無相關規定')).toBeInTheDocument()
  })
})

describe('regulations', () => {
  async function openList() {
    serve(answered('查無規定。', { refused: true, citations: [] }))
    const user = userEvent.setup()
    render(<App />)
    await user.type(input(), '學餐{Enter}')
    const opener = await screen.findByRole('button', { name: '查看收錄的法規' })
    await user.click(opener)
    return { user, opener, dialog: screen.getByRole('dialog', { name: '收錄的法規' }) }
  }

  it('opens from a refusal and lists the real data', async () => {
    const { dialog } = await openList()
    expect(within(dialog).getByText(`${REGULATIONS.length} 部`)).toBeInTheDocument()
    expect(within(dialog).getAllByRole('listitem')).toHaveLength(REGULATIONS.length)
  })

  it('filters by name', async () => {
    const { user, dialog } = await openList()
    await user.type(within(dialog).getByLabelText('搜尋法規名稱'), '學則')
    const matching = REGULATIONS.filter(({ title }) => title.includes('學則'))
    expect(within(dialog).getByText(`符合 ${matching.length} 部`)).toBeInTheDocument()
    expect(within(dialog).getAllByRole('listitem')).toHaveLength(matching.length)
  })

  it('closes with Escape and returns the focus', async () => {
    const { user, opener } = await openList()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    await waitFor(() => expect(opener).toHaveFocus())
  })
})

describe('default expanded citation', () => {
  it('opens only the first citation of the first answer', async () => {
    render(<App />)
    await askAll(['題一', '答一'], ['題二', '答二'])
    expect(openStates()).toEqual(['true', 'false'])
  })

  it('keeps restored answers collapsed; the first new answer opens', async () => {
    const { unmount } = render(<App />)
    await askAll(['題一', '答一'])
    unmount()

    render(<App />)
    expect(openStates()).toEqual(['false'])
    await askAll(['題二', '答二'])
    expect(openStates()).toEqual(['false', 'true'])
  })
})

describe('history', () => {
  it('is still there after a reload, and feedback still works', async () => {
    const { unmount } = render(<App />)
    await askAll(['題一', '答一'])
    unmount()

    render(<App />)
    expect(screen.getByText('答一')).toBeInTheDocument()
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)
    await userEvent.setup().click(screen.getByRole('button', { name: '有幫助' }))
    expect(await screen.findByText('感謝回饋')).toBeInTheDocument()
    expect(JSON.parse(fetchMock.mock.calls[0]?.[1].body).request_id).toBe(RID)
  })

  it('keeps a question that was still being answered when the page reloaded', async () => {
    serve(pending())
    const user = userEvent.setup()
    const { unmount } = render(<App />)
    await user.type(input(), '題一{Enter}')
    unmount()

    serve(answered('答一'))
    render(<App />)
    expect(screen.getByText('題一')).toBeInTheDocument()
    expect(screen.getByText('頁面重新整理，這題還沒回答完。')).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: '重試' }))
    expect(await screen.findByText('答一')).toBeInTheDocument()
  })

  it('cannot be cleared while an answer is being generated', async () => {
    serve(pending())
    const user = userEvent.setup()
    render(<App />)
    await user.type(input(), '題一{Enter}')
    expect(clearButton()).toHaveAttribute('aria-disabled', 'true')
    expect(clearButton()).toHaveAttribute('title', '回答產生中，完成後才能清除')
    await user.click(clearButton())
    expect(screen.getByText('題一')).toBeInTheDocument()
  })

  it('does nothing when there is nothing to clear', async () => {
    render(<App />)
    await userEvent.setup().click(clearButton())
    expect(screen.queryByText('已清除紀錄')).not.toBeInTheDocument()
  })

  it('goes back to the home page and can be undone', async () => {
    render(<App />)
    const user = await askAll(['題一', '答一'])
    await user.click(clearButton())
    expect(screen.queryByText('答一')).not.toBeInTheDocument()
    expect(screen.getByText('試試看')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: '復原' }))
    expect(screen.getByText('答一')).toBeInTheDocument()
    expect(screen.queryByText('試試看')).not.toBeInTheDocument()
    expect(window.localStorage.getItem(HISTORY_KEY)).not.toBeNull()
  })

  it('deletes the record at once and offers undo only for a while', async () => {
    render(<App />)
    await askAll(['題一', '答一'])
    vi.useFakeTimers()
    fireEvent.click(clearButton())
    expect(window.localStorage.getItem(HISTORY_KEY)).toBeNull()
    act(() => vi.advanceTimersByTime(UNDO_MS))
    expect(screen.queryByRole('button', { name: '復原' })).not.toBeInTheDocument()
  })

  it('a new question during the undo time becomes the first turn', async () => {
    render(<App />)
    const user = await askAll(['題一', '答一'])
    await user.click(clearButton())
    await askAll(['題二', '答二'])
    expect(document.querySelectorAll('main section')).toHaveLength(1)
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: '復原' })).not.toBeInTheDocument(),
    )
    expect(window.localStorage.getItem(HISTORY_KEY)).not.toContain('題一')
  })
})

describe('question navigation', () => {
  it('appears with two or more questions', async () => {
    render(<App />)
    await askAll(['題一', '答一'])
    expect(screen.queryByRole('navigation')).not.toBeInTheDocument()
    await askAll(['題二', '答二'])
    const nav = screen.getByRole('navigation', { name: '跳到之前的問題' })
    expect(within(nav).getByRole('link', { name: '第 2 題：題二' })).toHaveAttribute(
      'aria-current',
      'true',
    )
  })
})

describe('debug mode', () => {
  it('hides developer info by default and lists only uncited hits as related', async () => {
    render(<App />)
    expect(screen.queryByRole('spinbutton')).not.toBeInTheDocument()
    await askAll(['休學', '答一'])
    expect(screen.queryByText('18.42')).not.toBeInTheDocument()
    expect(screen.queryByText(/fake-llm/)).not.toBeInTheDocument()
    const related = screen.getByRole('button', { name: /其他相關條文/ }).parentElement!
    expect(within(related).getByText('假學則 第28條')).toBeInTheDocument()
    expect(within(related).queryByText('假學則 第3條')).not.toBeInTheDocument()
  })

  it('shows k, scores and model info', async () => {
    const fetchMock = serve(answered())
    const user = userEvent.setup()
    render(<App debug />)
    const k = screen.getByRole('spinbutton')
    await user.clear(k)
    await user.type(k, '3')
    await user.type(input(), '休學{Enter}')
    await screen.findByText(fakeAnswer.answer)

    expect(JSON.parse(fetchMock.mock.calls[0]?.[1].body).k).toBe(3)
    expect(screen.getByText('18.42')).toBeInTheDocument()
    expect(screen.getByText(/fake-llm/)).toBeInTheDocument()
  })
})
