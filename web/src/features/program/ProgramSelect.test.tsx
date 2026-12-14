import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { ProgramSelect } from './ProgramSelect'

describe('ProgramSelect', () => {
  it('shows a placeholder until a program is chosen, then reports changes', async () => {
    const onChange = vi.fn()
    render(<ProgramSelect value={null} onChange={onChange} />)
    const select = screen.getByRole('combobox', { name: '我的學制' })
    expect(select).toHaveDisplayValue('選學制')

    await userEvent.selectOptions(select, '各學制都看')

    expect(onChange).toHaveBeenCalledWith('全部')
  })
})
