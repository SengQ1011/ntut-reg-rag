/** 複製文字；成功回傳 true。navigator.clipboard 只在 https 或 localhost 有，其他情況回傳 false。 */
export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}
