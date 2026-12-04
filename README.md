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

可以試的問題：

| 問題 | 會看到 |
|---|---|
| 學生最多可以休學幾年？ | 回答與 1 條引用 |
| 申請抵免學分有什麼規定？ | 較長的回答、多條引用 |
| 學餐的營業時間是幾點？ | 拒答，可以打開「收錄的法規」 |

要注意的地方：

- **第一題比較慢**：模型要先載入，Ollama 可能要等 30–60 秒，之後每題約 3–8 秒。
- **8000 埠被佔用**（啟動時出現 `error while attempting to bind`）：換一個埠，例如 PowerShell `$env:REGRAG_PORT="8010"`、bash `REGRAG_PORT=8010 uv run python -m regrag.api`，再開 <http://127.0.0.1:8010>。
- **索引**：第一次提問時會自己建，不用先跑 `build_index.py`。`data/chunks.jsonl` 更新後也會自動重建。
- **Ollama 沒開**：網頁會顯示「模型服務暫時無法使用」，打開 Ollama 後按「重試」就好。
- **歷史對話**存在瀏覽器的 localStorage，按右上角「清除紀錄」可以清掉。
- 網址加 `?debug`（例如 <http://127.0.0.1:8000/?debug>）會顯示檢索分數、模型與 request ID。
- 改前端程式時用開發模式，改了會自動更新：API 開著，另開一個終端機 `cd web && npm run dev`，開它印出的網址（通常是 <http://localhost:5173>）。API 不在 8000 的話，先設 `REGRAG_API=http://127.0.0.1:8010`。

**請 AI agent 幫忙開**：把這段貼給它。

> 請照 README.md 的「開網頁」一節，在這台電腦把北科校規問答網頁開起來：裝好需要的套件，build 網頁，在背景啟動 API，確認首頁能打開、問「學生最多可以休學幾年？」能拿到附引用的回答，最後告訴我網址。8000 埠被佔用就換一個埠。不要改 repo 裡的任何檔案，也不要 commit。

## 環境變數

API key 和模型設定放在 `.env`（已在 `.gitignore`），欄位見 [.env.example](.env.example)：

```bash
cp .env.example .env   # 再填入 GEMINI_API_KEY
uv run --env-file .env python -m regrag.ask "問題"
```

- 程式不會自動讀 `.env`，要呼叫 LLM 的指令都要加 `--env-file .env`。測試不需要。
- Gemini 只認 `GEMINI_API_KEY`。google-genai 原本會優先用 `GOOGLE_API_KEY`，
  我們不採用這個行為，以免電腦上剛好有設就用錯 key。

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

（MVP 完成後填入：Recall@5、MRR、nDCG@10，並註明資料版本與 dev set 版本）
