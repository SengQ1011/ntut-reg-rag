import { ALL_PROGRAMS, type Program, type ProgramChoice } from '@/api/types'

/** 學制按鈕與「學制：…」那行用的文字 */
export function programLabel(program: ProgramChoice): string {
  return program === ALL_PROGRAMS ? '各學制都看' : program
}

/** 這題用的學制：手動選的優先，否則是後端篩的；都不知道就是 undefined。 */
export function scopeLabel(program?: ProgramChoice, applied?: Program[]): string | undefined {
  if (program !== undefined) return programLabel(program)
  if (applied === undefined) return undefined
  return applied.length > 0 ? applied.join('、') : programLabel(ALL_PROGRAMS)
}
