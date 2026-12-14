import data from '@/data/regulations.gen.json'

export interface Regulation {
  doc_id: string
  title: string
  source_url: string
  amended_date: string | null
}

/** 由 npm run gen:regulations 從 data/chunks.jsonl 產生，不要手改。 */
export const REGULATIONS: Regulation[] = data.regulations
export const FETCHED_DATE: string | null = data.fetched_date

export function filterRegulations(regulations: Regulation[], search: string): Regulation[] {
  const keyword = search.trim()
  return keyword ? regulations.filter(({ title }) => title.includes(keyword)) : regulations
}
