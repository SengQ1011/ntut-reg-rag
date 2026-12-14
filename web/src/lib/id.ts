/** crypto.randomUUID 只在 https 或 localhost 有；用區網 IP 開網頁（例如手機 demo）時要有備援。 */
export function newId(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  return Array.from(crypto.getRandomValues(new Uint32Array(4)), (n) => n.toString(16)).join('-')
}
