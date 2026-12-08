import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
// 本機字型，只載用到的字重；套件已用 unicode-range 切好，瀏覽器只抓頁面上出現的字
import '@fontsource/noto-sans-tc/400.css'
import '@fontsource/noto-sans-tc/500.css'
import '@fontsource/noto-sans-tc/700.css'
import '@fontsource/noto-serif-tc/600.css'
import '@fontsource/noto-serif-tc/700.css'
import './index.css'
import App from './App.tsx'
import { isDebug } from './lib/debug'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App debug={isDebug(window.location.search)} />
  </StrictMode>,
)
