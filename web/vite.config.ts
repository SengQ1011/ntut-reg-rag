/// <reference types="vitest/config" />
import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig, type ProxyOptions } from 'vite'

// 開發時 API 由 uv run python -m regrag.api 提供（預設 :8000），這裡轉過去，前端不用處理 CORS
const API_TARGET = process.env.REGRAG_API ?? 'http://127.0.0.1:8000'
const API_PATHS = ['/ask', '/feedback', '/healthz']

/** API 沒開時直接斷線，和正式版一樣；Vite 預設會回 502，畫面會變成一般的系統錯誤 */
function proxyTo(target: string): ProxyOptions {
  return {
    target,
    configure: (proxy) => {
      proxy.on('error', (_error, _request, response) => {
        response.destroy()
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  server: {
    proxy: Object.fromEntries(API_PATHS.map((path) => [path, proxyTo(API_TARGET)])),
  },
  build: {
    // FastAPI 會把這個資料夾掛在 /；產物不進 git（見根目錄 .gitignore）
    outDir: fileURLToPath(new URL('../src/regrag/api/static', import.meta.url)),
    emptyOutDir: true,
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    restoreMocks: true,
  },
})
