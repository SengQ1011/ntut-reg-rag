import { ALL_PROGRAMS, type ProgramChoice } from '@/api/types'

/** 學制按鈕與「學制：…」那行用的文字 */
export function programLabel(program: ProgramChoice): string {
  return program === ALL_PROGRAMS ? '各學制都看' : program
}
