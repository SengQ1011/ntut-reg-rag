# dev set 出題與標註準則

dev set 在 11/26 凍結（tag `dev-v1`），之後才開始調參。先出題再做系統，是為了避免不自覺地出「系統剛好答得出來」的題目。

## 出題（每人 10 題，共 40 題）

| 題型 | 每人題數 | 說明 | 例子 |
|---|---|---|---|
| 直接問 | 4 | 一個條文就能回答 | 加退選截止是什麼時候？ |
| 口語問法 | 3 | 用學生的說法，跟條文用詞不同 | 被當一半會怎樣？ |
| 要兩條以上 | 1 | 需要綜合兩個條文，或一條加例外 | 休學期間可以修課嗎？ |
| 版本相關 | 1 | 答案會因入學學年度而不同 | 112 入學的畢業學分要幾學分？ |
| 無解 | 1 | 校規裡沒有規定的問題，用來測試拒答 | 學校餐廳幾點開？ |

規則：
- 用自己或同學真的會問的話，不要打開條文照抄關鍵詞。用詞不匹配正是這個系統要解決的問題。
- 出題時不要用系統試問。
- 題目要落在 MVP 資料範圍內。

格式見 `tests/fixtures/dev.jsonl`（欄位定義在 `src/regrag/schemas.py` 的 `DevQuery`）。

`qtype` 欄位對應上表題型：直接問 `direct`／口語問法 `colloquial`／要兩條以上 `multi`／版本相關 `version`／無解 `unanswerable`。無解題的 `answerable` 必須是 false，其他題型必須是 true。

## 標註（qrels）

| 分數 | 意義 | 判斷方式 |
|---|---|---|
| 2 | 這條就能直接回答 | 只看這條，就能寫出正確答案 |
| 1 | 相關但不夠 | 定義、例外、前提條件，要配合其他條 |
| 0 | 不相關 | 不寫進 qrels |

- 在 `chunks.jsonl` 用關鍵字搜尋，把候選條文全部看過。不要只看系統的 top-k，否則系統漏掉的條文永遠不會被標到。
- 每題兩人獨立標註（出題者 + ④），不一致就討論後定案。Cohen's kappa 先當參考，低於 0.6 代表準則不夠清楚。
- 無解題沒有 qrels，`answerable` 設為 false，用來算拒答率。
- Recall@5 和 MRR：分數 ≥ 1 都算相關；nDCG@10 用 0／1／2 分級分數。
- 格式為 TREC qrels：`qid 0 chunk_id 分數`，見 `tests/fixtures/dev.qrels`。

## 凍結之後
- 發現標註錯誤可以修，但要記在 `eval/CHANGELOG.md`；不能因為「系統答不出來」就刪題。
- 另外留 10–20 題放 `eval/holdout.jsonl`，最後跑一次當對照，調參時不拿它的分數來改系統。

## 回歸基準（eval/baseline.json）
- CI 會跑 bm25 的 dev set run 檔，Recall@5 比 `eval/baseline.json` 掉超過 0.02 就失敗：
  `uv run python -m regrag.evaluation.regression --run eval/runs/bm25.trec`
- 基準檔記錄 qrels 的 sha256；qrels 改過就要重建基準，否則 CI 直接失敗。
- 更新基準（加 `--update`）只在兩種情況：檢索確實變好，或 qrels 修正。PR 說明要列出新舊數字與原因；
  不可為了讓 CI 變綠而調低基準。
