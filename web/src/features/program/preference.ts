/** 記住的學制存在 localStorage。讀寫失敗就當沒記住，頁面不能壞。 */
import { ALL_PROGRAMS, PROGRAMS, type ProgramChoice } from '@/api/types'

export const PROGRAM_KEY = 'regrag.program.v1'

const isChoice = (value: string | null): value is ProgramChoice =>
  value === ALL_PROGRAMS || PROGRAMS.some((program) => program === value)

export function loadProgram(): ProgramChoice | null {
  try {
    const value = window.localStorage.getItem(PROGRAM_KEY)
    return isChoice(value) ? value : null
  } catch {
    return null
  }
}

export function saveProgram(program: ProgramChoice): void {
  try {
    window.localStorage.setItem(PROGRAM_KEY, program)
  } catch {
    // 空間滿或被擋：這次開著的頁面仍記得
  }
}
