import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import { isDebug } from './lib/debug'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App debug={isDebug(window.location.search)} />
  </StrictMode>,
)
