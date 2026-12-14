# ntut-reg-rag
北科大校規問答 RAG。Python 3.11，用 uv 管理套件；網頁在 web/（Vite + React + TypeScript，用 npm）。

## 規則
- 每種共用資料（schemas.py 的型別或共用的檔案格式）由一個模組負責並提供入口，
  其他人一律用這個入口，不要另寫一份。src/regrag/ 的模組之間只透過 schemas.py 的型別與下表的入口互叫；
  scripts/ 是組裝層，可以呼叫各模組的入口。

  | 共用資料 | 負責 | 入口 |
  |---|---|---|
  | `Chunk`（data/chunks.jsonl） | ① | `regrag.ingest.load_chunks(path) -> list[Chunk]` |
  | doc2query 問法（data/expansions.jsonl） | ① | `regrag.ingest.load_expansions(path) -> dict[str, list[str]]`；建索引用 `regrag.ingest.load_query_lookup(path)`，條文修訂後（`text_hash` 不符）不回傳舊問法；完整紀錄用 `regrag.ingest.load_expansion_records(path)`；檢查問法和 chunks 是否一一對應用 `regrag.ingest.coverage_problems(chunks, records) -> list[str]` |
  | 法規快照紀錄（data/manifest.csv） | ① | `regrag.ingest.load_latest_main_snapshots(manifest_path) -> dict[str, SnapshotRecord]`：每部法規最新的本文快照，抓取日期看 `fetched_at` |
  | 收錄的法規名稱（data/chunks.jsonl 篇名＋data/inventory.csv 的 aliases） | ① | `regrag.ingest.load_collected_names() -> frozenset[str]`；比對前用 `regrag.ingest.normalize_name` |
  | `RetrievalResult` | ② | `regrag.retrieval.search(query, k=10) -> RetrievalResult`；篩選後要重排用 `regrag.retrieval.rerank_result(result, k=5, on_rerank=None) -> RetrievalResult`（模型載入或打分失敗時照原順序回傳，真的重排過才呼叫 `on_rerank`），實際會不會重排看 `regrag.retrieval.rerank_enabled() -> bool`（`REGRAG_RERANK=1`、有 CUDA，且模型沒有載入失敗），啟動時先載入模型用 `regrag.retrieval.prepare_rerank() -> bool` |
  | `Answer` | ③ | `regrag.llm.answer(query, k=5, backend="ollama") -> Answer`；要先拿到檢索結果再拿回答時用 `regrag.llm.answer_steps(query, k=5, backend="ollama", program=None, clarify=False, default_program=None)`，`clarify=True` 時第二步可能是 `Clarification` 而不是 `Answer` |
  | `DevQuery`（eval/dev.jsonl、eval/holdout.jsonl） | ④ | `regrag.evaluation.load_queries(path) -> list[DevQuery]` |
  | TREC run 檔（eval/runs/*.trec） | ④ 定格式（eval/guidelines.md），② 寫、④ 讀 | ② `regrag.retrieval.runfile.write_run` 寫、④ `regrag.evaluation.run_eval.load_run` 讀；往返測試在 `tests/test_trec_roundtrip.py` |
  | request log（logs/requests-*.jsonl） | ③ 寫（`regrag.api.request_log`）、④ 讀 | `regrag.evaluation.request_log.load_logged_answers(paths) -> list[LoggedAnswer]`；#31 之前缺 `refusal_reason` 的拒答，讀取時依檢索結果補回 |

- 讀寫共用資料前，先查上表，並搜尋 src/regrag/ 裡負責的模組有沒有入口。沒有就直接寫進負責的模組並匯出，
  再更新上表，不要在自己的模組另寫一份；開 PR 請該模組負責人 review。表太長時再搬到獨立文件。
- 不要修改 schemas.py，除非任務明說要改合約。改合約要開 PR，PR 說明列出影響哪些模組，
  至少一位受影響模組的負責人 approve 才能 merge。
- 需要改到其他模組時，直接改正確的地方，不要複製函式或繞路包一層補丁；
  交付時列出改了哪些模組，讓該模組負責人 review。
- 檢索（斷詞、倒排索引、BM25）必須自己寫，不可用 rank_bm25、Pyserini、LangChain、
  LlamaIndex 替代。rank_bm25 只能出現在 tests/ 當對照。
- 不要改寫條文原文；Chunk.text 必須和原始檔一致。
- 任何新函式都要有 pytest，測試用 tests/fixtures 的假資料，不要連網、不要呼叫 LLM。
- 假資料的 doc_id 一律以 `fake-` 開頭，不要混進 data/。
- eval/holdout.jsonl 與 eval/holdout.qrels（58 題，48 題有解）是驗證用的第二份題目：可以拿來比較檢索設定、做功能選擇（例如 #45 的 RRF），不拿來調個別參數，也不要因為系統答不出來而刪題或改標註。分數已經看過，報告時要註明它不是未看過的對照。
- 不要把 API key 寫進程式，一律讀環境變數（.env 已在 .gitignore）。
- 交付前執行：uv run ruff check . && uv run ruff format . && uv run pytest

## 網頁（web/）
- API 型別由 `npm run gen:api` 從 FastAPI 的 OpenAPI 產生到 web/src/api/schema.gen.ts，
  不要手寫或手改。改了 API 的 request／response 就重新產生並一起 commit（CI 會檢查）。
  只有 OpenAPI 描述不了的 SSE 事件外殼手寫在 web/src/api/types.ts，要和 src/regrag/api/stream.py 一致。
- 新函式與元件要有 Vitest 測試（*.test.ts／*.test.tsx 放在同一個資料夾）；
  一律 mock fetch，不連後端、不呼叫 LLM。假資料放 web/src/api/fixtures.ts，id 同樣以 `fake-` 開頭。
- web/src/components/ui/ 是 shadcn 產生的元件，用 `npx shadcn@latest add <名稱>` 加，盡量不手改。
- build 產物在 src/regrag/api/static/，不進 git。
- 交付前執行：cd web && npm run lint && npm run format && npm run typecheck && npm test

## 常用指令（標「未實作」的等對應模組完成）
- 安裝：uv sync
- 測試：uv run pytest
- 重建索引：uv run python scripts/build_index.py
- 產生 dev set run 檔（bm25 與 baseline）：uv run python scripts/run_retrieval.py
- 問答（未實作）：uv run python -m regrag.ask "問題"
- 評估：uv run python -m regrag.evaluation.run_eval --run eval/runs/xxx.trec [--qrels eval/dev.qrels] [--per-query]
- 回歸檢查（CI 也跑）：uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec [--update]
- 引用驗證（會呼叫 LLM，約 10 分鐘）：uv run python -m regrag.evaluation.citation_eval [--backend gemini] [--answers 已存的.answers.jsonl]
- 啟動 API（含 build 好的網頁）：uv run python -m regrag.api（request log 寫到 logs/）
- 網頁開發：先啟動 API，再 cd web && npm install && npm run dev，開它印出的網址（通常是 http://localhost:5173），改了會自動更新（/ask 等請求會轉給 :8000；API 不在 8000 就先設 REGRAG_API=http://127.0.0.1:8010）
- 網頁 build：cd web && npm run build，之後 uv run python -m regrag.api 就能直接開網頁
- 網頁除錯：網址加 ?debug（例如 http://127.0.0.1:8000/?debug）顯示 k 值、檢索分數、模型與 request ID
- 重新產生 API 型別：cd web && npm run gen:api
- 重新產生收錄的法規清單（data/chunks.jsonl 或 data/manifest.csv 改了要跑，CI 會檢查）：cd web && npm run gen:regulations
- 開網頁給人看：照 README「開網頁」
- 雙人標註一致性：uv run python -m regrag.evaluation.agreement A.qrels B.qrels [--pool 候選清單.txt]

## 程式風格
- 型別標註、函式短小、中文註解可以。不確定的地方直接問，不要自己猜。
