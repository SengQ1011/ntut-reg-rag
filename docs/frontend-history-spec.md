# 前端 MVP 實作規格：歷史對話＋MVP 畫板

給負責實作的人或 AI agent。照這份做，不用另外看畫板網頁也能完成。
只改前端（`web/`）和新增一支產生「收錄的法規」清單的腳本；**不改後端、不改 `schemas.py`、不改 API 契約**。

- 最終定案 demo：**2026-12-10**，要能完整跑（接真的 `/ask/stream`）。12/9 排練。
- 12/16 是課堂上台報告，用 12/10 定案的版本。

## 0. 目標與完成條件

目標：把現在的陽春版畫面換成 MVP 畫板的樣子，並加上歷史對話、題目導覽、清除紀錄＋復原、收錄的法規、深色模式。

完成條件（全部做到才算完成）：
1. 連問三題，三題的問答都留在畫面上，由上到下依時間排列；重新整理後已完成的問答還在。
2. 生成中、回答完成、拒答、錯誤（含重試）四種狀態都跟設計稿一致，淺色、深色都對。
3. 桌機有右側題目導覽；手機（≤760px）有跳轉膠囊和題目清單面板。
4. 清除紀錄有掉落動畫，5 秒內可以復原；生成中不能清除。
5. 拒答時可以打開「收錄的法規」，數量和名稱來自真資料。
6. 作業系統開啟「減少動態效果」時，所有動畫都跳過、直接切換。
7. `cd web && npm run lint && npm run format && npm run typecheck && npm test` 全部通過；新腳本有 pytest，`uv run ruff check . && uv run pytest` 通過。

不在範圍內：讓模型記得上一題（後端每題獨立查詢）、停止鍵、句子↔條文連動、句末小數字、原文標黃、相關度長條、查詢詞、k 選單（只在 `?debug` 出現，維持現狀）。

## 1. 設計稿

- 檔案：`docs/design/mvp/` 的 8 個 `.dc.html`（從畫板匯出，看 `docs/design/mvp/README.md`）。
- 線上畫板（同內容，可以互動）：https://claude.ai/artifact/51deffffcJwqTqmwG8jUi1 的「MVP（現有功能）」頁。
- 畫面上的法規名稱、條號、條文、日期、秒數都是**示意**，不是真資料；收錄清單裡的法規名稱和連結是從真資料抄的。
- 怎麼讀：版面和樣式寫在每個元素的 `style="…"`，共用樣式和動畫在 `<helmet><style>`；`{{ … }}` 是原型的變數；最下面的 `<script data-dc-script>` 是原型的互動邏輯，**當行為參考，不要照抄**（裡面很多是假資料和示意用的 toast）。

| 畫板 | 看什麼 |
|---|---|
| `M-Empty` | 空白頁（第一次進來／清除後）、首頁動畫 |
| `M-Loading` | 生成中（第二段）、清除按鈕停用 |
| `M-Answer` | 回答完成、引用條文、其他相關條文、👍👎、桌機題目導覽、清除動畫＋復原 |
| `M-Refused` | 拒答 |
| `M-Refused-Docs` | 拒答＋收錄的法規（桌機右側抽屜） |
| `M-Error` | 錯誤＋重試 |
| `M-Mobile` | 手機版回答完成、跳轉膠囊、題目清單面板 |
| `M-Mobile-Docs` | 手機版收錄的法規（底部面板） |

## 2. 現況

- `web/src/features/ask/useAsk.ts`、`askState.ts`：只存一題的狀態。送出新問題會中止舊請求、丟掉結果。這個狀態機（`idle → retrieving → generating → done／error`）保留，改成「每一題各有一份」。
- `AskResult.tsx`：陽春版，整個換掉。
- `AskForm.tsx`：Enter 送出、Shift+Enter 換行、中文選字時 Enter 不送出、500 字上限，這些行為保留，外觀換成設計稿的輸入膠囊。
- `Feedback.tsx`：送回饋的邏輯和原因清單保留（答了／拒答兩套原因已經跟設計稿一致），外觀換掉。
- `App.tsx`：標題列有一行副標「依據教務處公告法規回答・…」。**設計稿的標題列沒有副標，照設計稿拿掉**；「不會記得上一題」改由輸入框提示文字說明。
- `index.css`：shadcn 的顏色變數，`.dark` 已經有 `@custom-variant dark (&:is(.dark *))`。

## 3. 色彩與深色模式

### 3.1 顏色變數

全部顏色寫成 CSS 變數，放 `index.css` 的 `:root`（淺色）和 `.dark`（深色）。元件裡**不准直接寫色碼**。
下表「畫板變數」是設計稿裡的名字，用來對照；實作用「變數」那欄的名字。

| 變數 | 用途 | 畫板變數 | 淺色 | 深色 |
|---|---|---|---|---|
| `--bg-page` | 頁面底色 | bg-f6f8fa | #F6F8FA | #0D131A |
| `--bg-page-fade` | 頁面底色的透明版（漸層淡出用） | bg-rgba-246-248-250-0 | rgba(246,248,250,0) | rgba(13,19,26,0) |
| `--bg-surface` | 卡片、按鈕、輸入框底色 | bg-ffffff | #FFFFFF | #161E29 |
| `--bg-subtle` | 次一層的淺底 | bg-f9fbfd | #F9FBFD | #1A2330 |
| `--bg-hover` | 圖示按鈕滑過 | bg-e9eef3 | #E9EEF3 | #222D3A |
| `--bg-skeleton` | 載入骨架 | bg-eef2f6 | #EEF2F6 | #1E2833 |
| `--bg-skeleton-hi` | 載入骨架亮段 | bg-e1e8ef | #E1E8EF | #283444 |
| `--bg-control-off` | 送出鈕未啟用、導覽線 | bg-dce3ea | #DCE3EA | #2B3747 |
| `--bg-muted-strong` | 面板把手等（照設計稿用法） | bg-c9d7e8 | #C9D7E8 | #3A485C |
| `--bg-accent` | 使用者提問泡泡、主要按鈕 | bg-0b4a8f | #0B4A8F | #2F6DBF |
| `--bg-accent-soft` | 選中項目、滑過的淺藍底 | bg-e8f0fa | #E8F0FA | #16304F |
| `--bg-inverse` | toast、跳轉膠囊、提示框 | bg-0f1b2d | #0F1B2D | #2B3949 |
| `--bg-success-soft` | 生成中「已完成」打勾底 | bg-e6f4ec | #E6F4EC | #10301F |
| `--bg-warning-soft` | 「適用 …」標籤底 | bg-fff1db | #FFF1DB | #3A2A0F |
| `--bg-danger-soft` | 錯誤區塊底 | bg-fef3f2 | #FEF3F2 | #3A1714 |
| `--bg-scrim` | 抽屜／面板後面的遮罩 | bg-rgba-15-27-45-0-32 | rgba(15,27,45,0.32) | rgba(0,0,0,0.55) |
| `--fg-default` | 主要文字 | fg-0f1b2d | #0F1B2D | #E6EDF5 |
| `--fg-body` | 內文、條文 | fg-1e2b3c | #1E2B3C | #CDD7E2 |
| `--fg-muted` | 次要文字、圖示 | fg-4a5868 | #4A5868 | #9EADBF |
| `--fg-accent` | 連結、條文標題 | fg-0b4a8f | #0B4A8F | #8DB9F2 |
| `--fg-accent-hover` | 連結滑過 | fg-08386c | #08386C | #B6D3F8 |
| `--fg-on-accent` | 藍底／深底上的字 | fg-ffffff | #FFFFFF | #FFFFFF |
| `--fg-success` | 打勾、logo 下半圈 | fg-17784a | #17784A | #5FCB95 |
| `--fg-warning` | 「適用 …」標籤字 | fg-8a4b00 | #8A4B00 | #F0B866 |
| `--fg-danger` | 錯誤圖示 | fg-b42318 | #B42318 | #F49A90 |
| `--border-card` | 卡片、標題列按鈕外框 | bd-dce3ea | #DCE3EA | #2A3544 |
| `--border-control` | 外框按鈕、輸入框、引文左線 | bd-c9d7e8 | #C9D7E8 | #364357 |
| `--border-section` | 卡片內分段線 | bd-e3eaf2 | #E3EAF2 | #243040 |
| `--border-row` | 條文列之間的線 | bd-eef2f6 | #EEF2F6 | #202B37 |
| `--border-strong` | 導覽圓點、題號圈 | bd-9aabbd | #9AABBD | #6B7C90 |
| `--border-divider` | 分隔線（照設計稿用法） | bd-b8c6d6 | #B8C6D6 | #3E4D62 |
| `--border-divider-2` | 分隔線（照設計稿用法） | bd-d3dce6 | #D3DCE6 | #303C4C |
| `--border-accent` | 滑過／聚焦時的外框 | bd-0b4a8f | #0B4A8F | #5E97DC |
| `--border-danger` | 錯誤卡片外框 | bd-f1c4be | #F1C4BE | #6E2E27 |
| `--border-danger-soft` | 錯誤區塊下緣 | bd-f6d5d0 | #F6D5D0 | #5A2620 |
| `--focus-ring` | 鍵盤聚焦外框 | ol-0b4a8f | #0B4A8F | #8DB9F2 |
| `--shadow-accent-ring` | 目前題目圓點外圈 | sh-e8f0fa | #E8F0FA | #16304F |
| `--shadow-accent-14` | 藍色陰影 | sh-rgba-11-74-143-0-14 | rgba(11,74,143,0.14) | rgba(141,185,242,0.22) |
| `--shadow-accent-16` | 輸入框聚焦陰影 | sh-rgba-11-74-143-0-16 | rgba(11,74,143,0.16) | rgba(141,185,242,0.25) |
| `--shadow-08` | 輸入膠囊陰影 | sh-rgba-15-27-45-0-08 | rgba(15,27,45,0.08) | rgba(0,0,0,0.24) |
| `--shadow-16` | 浮層陰影 | sh-rgba-15-27-45-0-16 | rgba(15,27,45,0.16) | rgba(0,0,0,0.48) |
| `--shadow-18` | 底部面板陰影 | sh-rgba-15-27-45-0-18 | rgba(15,27,45,0.18) | rgba(0,0,0,0.54) |
| `--shadow-20` | toast 陰影 | sh-rgba-15-27-45-0-20 | rgba(15,27,45,0.20) | rgba(0,0,0,0.60) |
| `--shadow-22` | 跳轉膠囊陰影 | sh-rgba-15-27-45-0-22 | rgba(15,27,45,0.22) | rgba(0,0,0,0.60) |

shadcn 的變數改成指向上面的值，讓 `components/ui/` 的元件也跟著變：
`--background`→`--bg-page`、`--foreground`→`--fg-default`、`--card`／`--popover`→`--bg-surface`、`--primary`→`--bg-accent`、`--primary-foreground`→`--fg-on-accent`、`--muted-foreground`→`--fg-muted`、`--border`→`--border-card`、`--input`→`--border-control`、`--ring`→`--focus-ring`、`--destructive`→`--fg-danger`。
`.dark` 也要設 `color-scheme: dark`（原生捲軸、表單元件才會變深色）。

### 3.2 切換按鈕

- 位置：標題列最右邊，44×44 圓角 10px 外框按鈕，`aria-label="切換深色模式"`、`aria-pressed` 反映目前是否深色。
- 圖示是「日月轉輪」：按鈕裡有一個轉輪，圓心在按鈕**下方**（`transform-origin: 22px 52px`），太陽和月亮分別掛在轉輪上。每點一次轉輪**逆時針轉 90°**（累計角度 = `-90° × 點擊次數`），`0.6s cubic-bezier(0.65,0,0.35,1)`。淺色模式時顯示太陽。按鈕 `overflow: hidden`，所以只看得到目前那一個。看 `M-Answer` 的 `.tgl`／`.wheel`／`.spoke`。
- `dark` class 加在 **`<html>`**（不是包在某個 div 上）。沒自己寫顏色的字靠繼承 `body` 的顏色，dark 不在根元素上就不會變。
- 選擇存 `localStorage`（key 見 §5.4），沒存過就照 `prefers-color-scheme`。在 `index.html` 的 `<head>` 放一小段同步 script 先套上 class，避免重新整理時閃一下白。

### 3.3 切換效果

- 支援 View Transitions（`document.startViewTransition`）時：從按鈕中心畫圓形擴散，新畫面從圓心長出來，0.7 秒、`cubic-bezier(0.65,0,0.35,1)`。半徑 = 圓心到視窗最遠角落的距離。做法照 `M-Answer` 的 `onTheme`：對 `document.documentElement.animate({ clipPath: [...] }, { pseudoElement: '::view-transition-new(root)' })`，並且 `::view-transition-old(root), ::view-transition-new(root) { animation: none; mix-blend-mode: normal }`。
- 不支援時：根元素暫時加一個 class，讓所有元素的 background-color／color／border-color／box-shadow／fill／stroke 用 0.6 秒漸變，700ms 後拿掉這個 class（轉輪本身不要套這個漸變）。
- 減少動態效果開啟時：直接切換，轉輪也不轉動畫。

## 4. 字型與版面

- 字型：內文 Noto Sans TC（400／500／700），標題和條文引文用 Noto Serif TC（600／700）。
  **用本機字型，不要連 Google Fonts**（demo 現場可能沒網路）：裝 `@fontsource/noto-sans-tc`、`@fontsource/noto-serif-tc`，在 `main.tsx` 只 import 用到的字重（例如 `@fontsource/noto-sans-tc/400.css`）。這兩個套件已經用 `unicode-range` 切好，瀏覽器只會下載頁面上出現的字。設計稿 `<helmet>` 第一行的 Google Fonts 連結不要照抄。
  `font-family` 要有 `system-ui, sans-serif` 的備援。
- 現有的 Geist 字型（`@fontsource-variable/geist`）拿掉。
- 桌機：內容欄最寬 880px、置中；空白頁說明最寬 520px。頁面寬度斷點：1040px（題目導覽變窄、會自動隱藏）、760px（切成手機版）。
- 整頁結構（由上到下）：固定標題列 → 可捲動的對話區 → 固定在底部的輸入區（輸入膠囊＋「回答由 AI 產生，僅供參考，請以原文條文為準。」）。
- 對話區上緣有約 56px 的淡出漸層；輸入區上方用 `--bg-page` → `--bg-page-fade` 的漸層蓋住捲到後面的內容（設計稿 62% 處開始實色）。
- 細節數字（間距、字級、圓角）一律照設計稿的 inline style。

## 5. 狀態與資料

### 5.1 一題（turn）

```ts
interface Turn {
  id: string            // 前端產生，例如 crypto.randomUUID()
  query: string
  k: number
  state: AskState | { phase: 'aborted'; query: string; k: number }
                        // 沿用 askState.ts（不含 idle），另外加「已中止」
  restored: boolean     // 從 localStorage 還原的
}
```

畫面狀態是 `Turn[]`（依時間排）。建議寫成純函式 reducer（`features/history/historyState.ts`），React 那層只負責送請求和 dispatch，跟現在 `askState`／`useAsk` 的分工一樣。

### 5.2 動作

- **送出新問題**：同一時間最多一題在跑。有題目在跑時，先中止它的請求，**那一題留在清單裡、改成 `aborted`**，再在最後新增一題。送出後對話區捲到最底。
  `aborted` 的畫面做簡單就好：提問泡泡照常，下面一張小卡片（`--bg-surface`、`--border-card` 外框），一行 `--fg-muted` 文字「已中止：你送出了新問題」。沒有重試按鈕、沒有條文、沒有 👍👎。不存進 localStorage。在題目導覽裡照常算一題。
- **重試**：只有**最後一題**是 `error` 而且 `error.retryable` 時才有重試按鈕。重試是**就地換掉那一題**（同一個位置、同一個 query／k），不新增。
- **清除紀錄**：見 §9.2。生成中（任何一題是 `retrieving`／`generating`）不能清除。
- **回饋**：每題的回饋元件用 `requestId` 當 `key`，換了回答就重置。從 localStorage 還原的題目也要能按 👍👎（requestId 有存）。回饋送過與否**不存**，重新整理後可以再按，後端會多收一筆，可以接受。

### 5.3 送出中的提示文字

- 清單是空的：`問校規，例如「學生申請雙主修需要符合哪些條件？」`
- 清單有內容：`新問題請寫完整，我不會記得上一題`

### 5.4 保存（localStorage）

- key：`regrag.history.v1`（對話）、`regrag.theme`（`'light'`／`'dark'`）。
- 只存 `done` 的題（含拒答）：`{ id, query, k, requestId, answer }`，`answer` 是完整的 `Answer` JSON。`error` 和進行中的題不存。最多 20 題，超過丟最舊的。
- 每次有題目變成 `done`、清除生效時寫入。存的時候 `aborted`／`error` 的題直接略過（重新整理後就不見）。
- 讀寫都包 `try/catch`；失敗就只存在記憶體，頁面不能壞。
- 載入時檢查形狀（至少 `answer.answer` 是字串、`answer.citations` 和 `answer.retrieval.hits` 是陣列）；不對就整份丟掉、清空這個 key。
- 不要把提問內容寫進 console 或送到任何伺服器（除了原本的 `/ask`、`/feedback`）。

## 6. 各狀態畫面

每一題是一個 `<section id="turn-N" data-turn="N-1">`（N 從 1 開始），裡面依序是：使用者提問泡泡（靠右，`--bg-accent` 底，圓角 16/16/4/16）→ 回答卡片（靠左，圓角 16/16/16/4）→（回答完成時）動作列。

### 6.1 空白頁（`M-Empty`）

由上到下：logo（64px）→ 標題「北科校規問答」（Noto Serif TC 34px）→ 說明「用日常說法問就可以。只依據已收錄的北科校規回答，每個回答都附原文出處。」→「試試看」＋ 3 顆範例題膠囊。
範例題（dev set 原文，順序固定）：
1. `學生最多可以休學幾年？`（dev-003）
2. `如果我想同時念兩個專業，可以申請雙主修嗎？`（dev-022）
3. `學生補發學生證需要繳交多少費用？`（dev-012）

點範例題 = 直接送出那一題（不是只填進輸入框）。
空白頁和「清除後回到的首頁」是**同一個元件**，動畫見 §9.1。

### 6.2 生成中（`M-Loading`）

兩段式，對應現有的 `retrieving` → `generating`：
- `retrieving`：卡片裡第一行是脈動圓點＋「正在找相關條文…」，下面 2～3 條骨架（`.sk`，`shimmer` 動畫）。設計稿只畫了第二段，這一段照同樣的版面做。
- `generating`：
  - 第一行：綠色打勾＋「檢索完成，找到 {hits.length} 條相關條文」
  - 第二行：脈動圓點＋「正在整理回答…」，右邊「已等 {秒數} 秒」（從送出開始算，每秒更新；用 `startedAt`）
  - 說明：「模型在本機執行，通常需要 10 到 20 秒。」
  - 「先看找到的條文」：把 `retrieval.hits` 用 §7 的條文列列出來，全部收合。
- 外層 `role="status" aria-live="polite"`。
- 標題列的「清除紀錄」停用，見 §9.2。

### 6.3 回答完成（`M-Answer`）

- 回答文字：`answer.answer`，保留換行（`white-space: pre-line`），17px、行高 1.9。
- 「引用條文」：`answer.citations` 的順序，每條用 `chunk_id` 去 `answer.retrieval.hits` 找到完整 `Chunk`，用 §7 的條文列顯示。找不到的 citation 跳過（不要壞）。
- 「其他相關條文 {N} 條」：`retrieval.hits` 裡沒被引用的，整組預設收合，點標題展開；N=0 就不顯示這一組。
- 動作列（卡片下方、靠左）：複製（複製 `answer.answer`，toast「已複製回答」）、👍、👎。
  - 👍：送出，toast「感謝回饋」。
  - 👎：卡片下方展開「哪裡有問題？（選填）」原因膠囊（單選、可取消）＋「補充說明（選填）」輸入框（placeholder `補充說明（選填），例如正確的條文或你期待的答案`）＋「送出回饋」。送出後收起，toast「感謝回饋，我們會參考改進」。
  - 送出失敗：toast「回饋沒有送出，請再試一次」，保留填的內容。
- `?debug` 時另外顯示模型、秒數、request ID 和檢索分數（沿用現在的 `ScoredHits` 資訊，樣式可以簡單）。

### 6.4 拒答（`M-Refused`）

`answer.refused === true` 時：
- 卡片上方標題「校規中查無相關規定」，下面 `answer.answer`。
- 「想確認這題在不在範圍內？」＋「查看收錄的法規」按鈕 → 打開 §8 的抽屜／面板。
- 「檢索到的條文 · {hits.length} 條・模型判斷無法據此回答」：全部 hits，預設收合。
- 回饋原因用拒答那套（`should_answer`、`other`）。

### 6.5 錯誤（`M-Error`）

- 卡片外框 `--border-danger`；上方紅色區塊（`role="alert"`，`--bg-danger-soft`）：錯誤圖示＋「回答沒有產生成功」＋ `error.detail`。
- 右側「重試」外框按鈕（白底、`--border-control` 外框、`--fg-accent` 字、垂直置中），**只有最後一題、而且 `error.retryable` 時才出現**。連不上後端或收到一半斷線也算 `retryable`；模型服務沒開（503）由後端標成 `retryable`。
- 有 `error.retrieval` 時下面列「已找到的條文　檢索有完成，可以先看這 {N} 條」，全部收合。
- 有 `error.requestId` 時最下面小字「回報問題時請附上 ID：{requestId}」。

## 7. 條文列（引用條文、其他相關條文、已找到的條文共用）

- 整列是一個 `<button>`（`aria-expanded`），最小高度 44px，不換行。左邊 16px 箭頭（展開時轉 90°，0.2s），只用箭頭表示展開／收合，**不寫「看原文」**。
- 標題：`{doc_title}　{article_no}`（中間全形空白），`--fg-accent`、字重 500；滑過只變 `--fg-accent-hover`，不加底線。
- 標題後面的小資訊（有才顯示）：`applies_to` → 「適用 {applies_to}」標籤（`--bg-warning-soft`／`--fg-warning`）；`chapter` → `--fg-muted` 小字。
- 展開後（高度用 `grid-template-rows: 0fr → 1fr` 動畫，0.26s）：
  - 條文原文 `chunk.text`：Noto Serif TC 15px、行高 2，左邊 2px `--border-control` 線。
  - 下一行：`{office}・最後修正 {amended_date}`（`amended_date` 是 null 就只顯示 office）＋「開啟原文 ↗」外框小按鈕，`<a href={source_url} target="_blank" rel="noreferrer">`。
- **預設展開規則**：這次瀏覽（這次載入頁面）中**第 1 則完成的回答**的**第 1 條引用**預設展開；其他全部收合，包含之後的回答和從 localStorage 還原的回答，桌機手機都一樣。實作：用一個模組層級（或 context）的旗標記「這次載入是否已經展開過」。
- 收合的條文內容一樣要在 DOM 裡（不要條件渲染掉），隱藏用 `visibility: hidden`＋高度 0。注意：§9.2 清除動畫不能靠父層 `visibility: hidden` 藏東西，因為這裡展開的內容自己寫了 `visibility: visible`，會蓋掉父層。

## 8. 收錄的法規

### 8.1 資料（build 前產生，不改 API）

- 新腳本 `scripts/export_regulations.py`：
  - 用 `regrag.ingest.load_chunks(path)` 讀 chunks（預設 `data/chunks.jsonl`，可用參數指定），依 `doc_id` 分組，保留第一次出現的順序。
  - 每部法規輸出 `{ doc_id, title, source_url, amended_date }`。`title` 是 `doc_title` 去掉開頭的「國立臺北科技大學」（設計稿這樣顯示，例如「學則」）；去掉後變空字串就用原名。
  - 另外輸出 `fetched_date`：清單上各法規最新一次抓取（`regrag.ingest.load_latest_main_snapshots`）裡最早的那天（`YYYY-MM-DD`），讀不到就是 null。
  - 寫到 `web/src/data/regulations.gen.json`：`{ "fetched_date": "...", "regulations": [...] }`，key 排序固定、結尾換行，讓 diff 乾淨。
- `web/package.json` 加 `"gen:regulations": "uv run python ../scripts/export_regulations.py ../data/chunks.jsonl src/data/regulations.gen.json && prettier --write src/data/regulations.gen.json"`。
- **產生的 JSON 要 commit**（跟 `schema.gen.ts` 一樣），這樣 `npm run dev`、`npm test` 不用先跑 Python。法規有增減（重切 chunks）後要重跑 `npm run gen:regulations`。
- CI（`.github/workflows/ci.yml` 的 web job，已經有裝 uv）在 `gen:api` 那行後面加一行：`npm run gen:regulations && git diff --exit-code -- src/data/regulations.gen.json`，忘了重新產生就會擋下來。
- `feat/api` 目前沒有 `data/chunks.jsonl`（在 main 上，目前 62 部法規、777 條）。**做這一節之前先 merge main。**
- 腳本要有 pytest（用 `tests/fixtures` 的假 chunks，`doc_id` 以 `fake-` 開頭）：分組與順序、去掉前綴、`amended_date` 是 null、manifest 不存在。

### 8.2 畫面

- 入口：拒答卡片的「查看收錄的法規」。
- 桌機（`M-Refused-Docs`）：右側抽屜，後面加 `--bg-scrim` 遮罩；點遮罩、按 Esc、按關閉鈕（`aria-label="關閉收錄的法規"`）都會關。
- 手機（`M-Mobile-Docs`）：底部面板，一樣有遮罩。打開時 62% 畫面高度；往上拉或點把手展開到 92%，往下拉縮回 62%，再往下拉關閉。清單可捲動但不顯示捲軸，用底部淡出表示下面還有。
- 內容：
  - 標題「收錄的法規」，旁邊數量「{N} 部」；有搜尋字時改成「符合 {N} 部」。N 從資料算，不寫死。
  - 「法規抓取日期：{fetched_date}」（null 就不顯示這行）。
  - 搜尋框（placeholder `搜尋法規名稱，例如「選課」`）：用名稱包含比對，即時篩選。沒有結果時顯示「找不到名稱含「{搜尋字}」的法規。」＋「試試別的關鍵字，例如「學分」「畢業」「休學」。」
  - 每列：左邊名稱、下面小字「最後修正 {amended_date}」；**右邊**「原文 ↗」（新分頁開 `source_url`），按鈕對齊名稱**第一行**。
  - 名稱**最多 2 行**，超過才用「…」截斷（`-webkit-line-clamp: 2`），滑鼠移上去用 `title` 顯示全名。
- 打開時焦點移到抽屜裡，關閉時回到「查看收錄的法規」按鈕；開著時背景不能捲動。

## 9. 動畫

全部動畫在 `prefers-reduced-motion: reduce` 時跳過，直接切到結果（見 §9.4）。

### 9.1 首頁落下

- 首頁的 4 個區塊（logo、標題、說明、範例題）依序從上方落下並回彈：`translateY(-160px)、opacity 0` → 原位，`0.6s cubic-bezier(0.34,1.4,0.64,1)`，延遲 0／0.06／0.12／0.18s。
- **每次載入**（有歷史紀錄就不會看到首頁，自然不播）和**清除紀錄後回到首頁**都播同一套。做在首頁元件自己身上（mount 時播），不要另外寫兩份。

### 9.2 清除紀錄（倒垃圾）

按鈕：標題列「清除紀錄」（桌機有字＋垃圾桶圖示；手機只有圖示，`aria-label="清除紀錄"`）。不需要確認視窗，因為可以復原。

1. 生成中：按鈕停用，提示「回答產生中，完成後才能清除」，`aria-label="清除紀錄（回答產生中，暫時不能用）"`。用 `aria-disabled="true"`（不要用原生 `disabled`，不然有些瀏覽器滑鼠移上去不會顯示 `title`），點了不做事。清單是空的時候也不做事。
2. 開始時，找出對話區裡**畫面上看得到**的卡片（`main section > *`，和對話區的可視範圍有交集的）。
3. 畫面外的卡片：不播動畫，直接 `opacity: 0`。**不能用 `visibility: hidden`**（理由見 §7 最後一點）。
4. 看得到的卡片：**從最新一題（最下面）開始**往上，每塊延遲 +0.07s，播 `trashDrop`：
   `0%: translateY(0) rotate(0)` → `15%: translateY(-10px) rotate(-0.2 × 角度)`（先彈一下）→ `100%: translateY(115vh) rotate(角度)、opacity 0.9`，
   `0.7s cubic-bezier(0.5,0,0.9,0.5)`。角度左右交錯：第 0、2、4… 塊 `7deg`，第 1、3… 塊 `-5deg`。
   動畫期間對話區 `overflow: hidden`，題目導覽淡出（0.2s）。
5. 等**最後一塊**（最上面那塊）的 `animationend`，隔 **0.12 秒**切到首頁（首頁播 §9.1）。保險：開始後 **3 秒**還沒收到 `animationend` 就強制切換。沒有看得到的卡片就直接切換。
6. 切到首頁的同時，底部（輸入框上方）出現深色膠囊「已清除紀錄　**復原**」，顯示 **5 秒**。
   - 這 5 秒內**還不刪 localStorage**，只在畫面上清掉；5 秒到了才真正刪。
   - 點「復原」：取消計時，對話回到畫面，每題從下方浮回原位（`translateY(48px)、opacity 0` → 原位，`0.45s cubic-bezier(0.22,1,0.36,1)`，每題延遲 +0.06s），捲動位置回到最底。
   - 5 秒內送出新問題：視同清除生效（立刻刪 localStorage、膠囊消失），新問題成為第 1 題。
   - 5 秒內關掉或重新整理頁面：localStorage 還沒刪，重新整理後紀錄還在。可以接受，不用處理。

### 9.3 其他小動畫

- toast：淡入 0.22s、上移 8px；顯示 1.8 秒後淡出 0.18s。同時只有一個。
- 條文列展開、箭頭轉動：見 §7。
- 生成中：脈動圓點 `pulse 1.2s`、骨架 `shimmer 1.6s`。

### 9.4 減少動態效果

`prefers-reduced-motion: reduce` 時：
- 掉落、首頁落下、復原浮回、深色模式擴散與轉輪、膠囊翻轉、面板滑動、脈動、骨架閃光全部不播。
- 清除：直接切到首頁＋顯示復原膠囊（5 秒規則不變）。
- 深色模式：直接換色。
- 判斷用 `window.matchMedia('(prefers-reduced-motion: reduce)')`，CSS 那邊也要寫對應的 `@media`。

## 10. 題目導覽

兩題以上才出現。「目前所在題」= 最後一個上緣進入對話區上方 35% 範圍內的題目；捲到底（差 4px 內）就是最後一題。點導覽跳題時用平滑捲動，捲動中 700ms 內不要重算目前題（避免跳來跳去）。

### 10.1 桌機（> 760px，`M-Answer`）

- 對話區右側中間的一排圓點，每題一個，中間有一條細線（`--bg-control-off`）。
- 目前題：實心 `--bg-accent` 圓點加 `--shadow-accent-ring` 外圈；其他：空心 `--border-strong`。
- 滑過或鍵盤聚焦時，左邊出現深色提示框顯示該題的提問全文。
- 每個圓點是 `<a href="#turn-N" aria-label="第 N 題：{提問}">`，外層 `<nav aria-label="跳到之前的問題">`。
- 寬度 > 1040px：一直顯示。760～1040px：圓點變窄、貼右邊，捲動時出現，停止捲動 1.8 秒後淡出（滑過或聚焦時保持顯示）。

### 10.2 手機（≤ 760px，`M-Mobile`）

- 平常底部是輸入膠囊。**往上捲到不是最新一題時**，深色「跳轉膠囊」從輸入膠囊上緣往下滑出、蓋住輸入膠囊（跟輸入膠囊同大小）；回到最新一題或捲到底時翻回輸入膠囊。在最新一題裡小幅捲動不會翻。
- 跳轉膠囊：左「上一題」、中間「第 N / M 題 ⌄」、右「下一題」（`aria-label` 照寫；第一題／最後一題時對應按鈕變淡、不能按）。
- 點中間：從底部滑出題目清單面板（標題「跳到哪一題」），每列是題號圓圈＋提問（一行截斷），目前題反白。點哪題跳哪題並關閉面板；點遮罩或關閉鈕關閉。
- 動畫時間照 `M-Answer` 的 `.fA`／`.fB`／`.bsheet` 樣式。

## 11. 無障礙

- 所有可點的東西都是 `<button>` 或 `<a href>`，觸控目標 ≥ 44px（條文列的「開啟原文」可以 36px）。
- 只有圖示的按鈕都要 `aria-label`；裝飾用的 SVG 加 `aria-hidden="true"`。
- 鍵盤聚焦外框：2px `--focus-ring`。
- 抽屜、面板開著時可以用 Esc 關，焦點不要跑到後面。
- 對比：文字 4.5:1 以上。深色模式的值已經照這個挑過，改顏色時要再檢查。

## 12. 建議的檔案拆法

只是建議，可以調整，但要維持「狀態是純函式、畫面元件只吃 props」。

```
web/src/
  features/history/historyState.ts(+test)  Turn[] 的 reducer：新增、取代、重試、事件、清除、復原
  features/history/useHistory.ts(+test)    送請求、中止、dispatch；取代現在的 useAsk
  features/history/storage.ts(+test)       localStorage 讀寫與形狀檢查
  features/theme/                          深色模式切換、轉輪按鈕
  features/thread/                         Turn、AnswerCard、RefusedCard、ErrorCard、LoadingCard、CitationRow、ActionBar
  features/nav/                            QuestionRail（桌機）、JumpPill＋QuestionSheet（手機）
  features/regulations/                    RegulationsDrawer（桌機抽屜／手機面板共用內容）
  features/home/Hero.tsx                   空白頁＋落下動畫
  components/Toast.tsx                     toast 與復原膠囊
  data/regulations.gen.json                §8.1 產生
```

`askState.ts` 的單題狀態機可以留著給 `historyState` 用；`useAsk.ts` 被 `useHistory` 取代後刪掉，測試搬過去。

## 13. 測試（Vitest，一律 mock fetch）

- `historyState`：新增一題；送新問題時進行中那題變成 `aborted`、新題加在最後；重試只換最後一題、非 retryable 不能重試；晚到的舊事件被忽略；清除與復原。
- `storage`：只存 done；超過 20 題丟最舊；壞掉的 JSON、形狀不對整份丟掉；localStorage 丟例外時不壞。
- `App`：連問三題都在畫面上；重新整理（重新 render 並讀 localStorage）後還在；生成中清除按鈕 `aria-disabled`；清除後出現首頁和「復原」，點復原回來；5 秒後 localStorage 被清掉（用 fake timers）；第一則回答的第一條引用展開、其他收合、還原的回答全部收合；拒答點「查看收錄的法規」打開清單、搜尋可以篩選。
- 測試環境裡 `matchMedia` 設成 reduce，讓動畫直接跳過，不要在測試裡等動畫。
- 樣式和動畫本身不用測。

## 14. 排練前檢查（12/9 前，人工）

1. 後端用真的 `/ask/stream`，3 題範例題各跑一次，確認回答和引用條號是對的。之前 log 裡休學題曾被標成學則第 1 條，`d1229ec` 可能已修好，**還沒驗證**。
2. 再跑一題一定會拒答的（例如「學餐的營業時間是幾點？」），打開收錄的法規，數量是 62 部（以當時 chunks 為準）。
3. 關掉後端送一題，確認錯誤畫面和重試。
4. 桌機、手機寬度、淺色、深色各看一次；系統開「減少動態效果」再看一次清除和深色切換。
5. 清除 → 復原；清除 → 等 5 秒 → 重新整理，確認紀錄真的不見。

## 15. 已確認的決定（2026-12-04）

- 送出新問題時上一題還在生成：上一題留一張「已中止」卡片（§5.2）。
- 字型用本機檔（§4）。
- 收錄清單 JSON commit 進 repo，CI 檢查有沒有忘了重新產生（§8.1）。
- 標題列不放副標（以後可能收錄教務處以外的法規，所以不寫單位）。

## 16. 注意

- 這個功能不讓模型記得上一題，畫面上的文字不能暗示它記得。
- 不提供假的「停止」按鈕（後端還是會跑完 LLM），這個決定不變。
- 不要改 `src/regrag/` 底下的 API 與 `schemas.py`；`web/src/api/schema.gen.ts` 不要手改。
