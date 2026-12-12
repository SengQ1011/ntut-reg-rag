# ntut-reg-rag

北科大校規問答 RAG（資訊檢索與應用期末專題）。目標：輸入問題，BM25 找出相關條文，本機 LLM 根據條文回答並附條號與原文連結。

## 快速開始

```bash
# 1. 安裝 uv：https://docs.astral.sh/uv/getting-started/installation/
# 2. 安裝套件（會自動裝 Python 3.11）
uv sync
# 3. 跑測試
uv run pytest
```

Windows 請另外設定一次 `PYTHONUTF8=1`，設定後重開終端機：

```powershell
[Environment]::SetEnvironmentVariable("PYTHONUTF8", "1", "User")
```

沒設的話，把指令輸出導到檔案或管線（例如 `> result.txt`、`| findstr`）時，Python 會改用系統的舊編碼（英文版 Windows 是 cp1252），印中文會丟 `UnicodeEncodeError` 或變亂碼。直接印在終端機上不受影響。

## 開網頁

要先裝好：[uv](https://docs.astral.sh/uv/getting-started/installation/)、[Node.js](https://nodejs.org/) 22 以上，以及下面其中一種模型：

- **Ollama（預設）**：裝 [Ollama](https://ollama.com/download) 後執行 `ollama pull qwen3:8b`（約 5 GB，需要約 6 GB 顯示記憶體）。
- **Gemini**：沒有顯示卡時用。照下面「環境變數」填好 `.env` 的 `GEMINI_API_KEY`，並加上一行 `REGRAG_BACKEND=gemini`。

```bash
uv sync
cd web
npm ci
npm run build        # 產生網頁到 src/regrag/api/static/
cd ..
uv run python -m regrag.api              # 用 Ollama
uv run --env-file .env python -m regrag.api   # 用 Gemini
```

看到 `Uvicorn running on http://127.0.0.1:8000` 後，用瀏覽器開 <http://127.0.0.1:8000>。按 Ctrl+C 關閉。

要注意的地方：

- **第一題比較慢**：要等模型載入。
- **8000 埠被佔用**（啟動時出現 `error while attempting to bind`）：換一個埠，例如 PowerShell `$env:REGRAG_PORT="8010"`、bash `REGRAG_PORT=8010 uv run python -m regrag.api`，再開 <http://127.0.0.1:8010>。
- **索引**：第一次提問時會自己建，不用先跑 `build_index.py`。`data/chunks.jsonl` 更新後也會自動重建。
- **Ollama 沒開**：網頁會顯示「模型服務暫時無法使用」，打開 Ollama 後按「重試」就好。

## 環境變數

API key 和模型設定放在 `.env`（已在 `.gitignore`），欄位見 [.env.example](.env.example)：

```bash
cp .env.example .env   # 再填入 GEMINI_API_KEY
uv run --env-file .env python -m regrag.ask "問題"
```

- 程式不會自動讀 `.env`，要呼叫 LLM 的指令都要加 `--env-file .env`。測試不需要。
- Gemini 只認 `GEMINI_API_KEY`。google-genai 原本會優先用 `GOOGLE_API_KEY`，
  我們不採用這個行為，以免電腦上剛好有設就用錯 key。

### 檢索重排（選用，預設關閉）

有 CUDA GPU 時可以開啟重排，做法與數據見 [ADR 0005](docs/decisions/0005-rerank.md)。第一次執行會下載重排模型。

```bash
REGRAG_RERANK=1 uv run --extra rerank python -m regrag.api                       # bash
$env:REGRAG_RERANK="1"; uv run --extra rerank python -m regrag.api               # PowerShell
```

沒有 CUDA 時會印出提醒，照原本的檢索順序回答。每題實際有沒有重排記在 request log 的 `reranked`。

## 分工與模組

| 模組 | 負責 | 位置 | 對外函式 |
|---|---|---|---|
| ① 資料建置 | 鄭錦鑫 | `src/regrag/ingest/`、`data/` | `load_chunks()` |
| ② 檢索算法 | 林信頤 | `src/regrag/retrieval/` | `search()` |
| ③ LLM 與介面 | 葉凱成 | `src/regrag/llm/`、`src/regrag/api/` | `answer()` |
| ④ 評估與文檔 | 楊子力 | `src/regrag/evaluation/`、`eval/` | — |

介面合約在 `src/regrag/schemas.py`，假資料在 `tests/fixtures/`。還沒拿到別人的真資料前，先用假資料開發。

## 文件

- [第一週 Kickoff 計畫](docs/kickoff.md)：12/1 MVP 的完成條件、每日分工、風險
- [dev set 出題與標註準則](eval/guidelines.md)
- 期末報告、簡報放在組內共用的 Google Drive 資料夾

## 協作規則

- 不直接推 main，一律開 PR；每個 PR 至少一位其他組員 review，作者要能口頭解釋改了什麼。
- 改 `schemas.py` 要開 PR，說明列出影響哪些模組，至少一位受影響模組的負責人 approve 才能 merge。
- CI（ruff + pytest）綠燈才能 merge。
- 寫程式的 AI 請先讀 `AGENTS.md`（Claude Code 需 v2.1.277 以上才會自動讀，舊版請先 `claude update`）。

## 評估數字

dev set `dev-v1`（35 題有解，無解題不算）；資料為 `data/chunks.jsonl` 777 條。

| 設定 | Recall@5 | MRR | nDCG@10 |
|---|---|---|---|
| bm25（正式版，含 doc2query 問法） | 0.3185 | 0.8898 | 0.6666 |
| bm25-noexp（不加問法，#29 版） | 0.2840 | 0.7952 | 0.5982 |
| baseline（單字切分、無詞庫） | 0.1577 | 0.5756 | 0.3711 |

- Recall@5 與 MRR 把 1 分、2 分都算相關；nDCG@10 用 0／1／2 分級。
- 每題平均有 13.5 條相關條文，前 5 名全對時 Recall@5 最高也只有 0.455。
- bm25 的數字就是 `eval/baseline.json`，CI 用它做回歸檢查。重建基準時這張表要一起更新。
- 重現：`uv run python scripts/run_retrieval.py`，再對 `eval/runs/` 的兩個檔案跑 `run_eval`。
