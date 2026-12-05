/// <reference types="vitest/config" />
import { fileURLToPath, URL } from 'node:url'

import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// 開發時 API 由 uv run python -m regrag.api 提供（預設 :8000），這裡轉過去，前端不用處理 CORS
const API_TARGET = process.env.REGRAG_API ?? 'http://127.0.0.1:8000'
const API_PATHS = ['/ask', '/feedback', '/healthz']

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  server: {
    proxy: Object.fromEntries(API_PATHS.map((path) => [path, API_TARGET])),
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
