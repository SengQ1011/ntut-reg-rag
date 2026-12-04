# 0003 共用資料由負責模組提供入口，取代「只列三個函式」

日期：2026-12-02
狀態：已採用（2026-12-04 群組討論）。入口表以 AGENTS.md「規則」為準，這裡只記錄決定的原因。

## 決定
- 模組邊界從「只透過 load_chunks／search／answer 互叫」改成一條原則：
  **每一種共用資料（schemas 型別或檔案格式）由一個模組負責，由它提供讀取入口；其他人一律用這個入口，不要另寫一份。**
- 目前的分配：

| 共用資料 | 負責 | 入口 |
|---|---|---|
| `Chunk`（data/chunks.jsonl） | ① | `regrag.ingest.load_chunks(path)` |
| `RetrievalResult` | ② | `regrag.retrieval.search(query, k=10)` |
| `Answer` | ③ | `regrag.llm.answer(query, k=5, backend="ollama")` |
| `DevQuery`（eval/dev.jsonl、eval/holdout.jsonl） | ④ | `regrag.evaluation.load_queries(path)`（新增） |
| TREC run 檔（eval/runs/*.trec） | ④ 定格式（eval/guidelines.md），② 寫、④ 讀 | 用往返測試保證兩邊一致，見下 |

- src/regrag/ 裡的模組之間，仍然只透過上表的入口互叫。`scripts/` 是組裝層，可以呼叫各模組的入口。
- 某個模組比負責人更早需要入口時：直接寫進負責的模組，交付時列出來給負責人 review（就是 AGENTS.md「改正確的地方」那條），不要在自己的模組裡另寫一份。
- 一邊寫、一邊讀的檔案格式（目前只有 TREC run 檔）要有往返測試：② 寫出來的檔案，④ 要能讀回來而且內容對得上。
- 不變的部分：型別仍然只放 schemas.py，改合約的流程照舊，也不開放模組之間任意 import。

## 原因
review #18 時發現，src 裡讀 dev set 的 `load_queries` 有兩份，而且行為已經不一樣：

| 位置 | 加入時間 | 編碼 |
|---|---|---|
| ② `retrieval/runfile.py` | #10，11/27 | `utf-8` |
| ④ `evaluation/run_eval.py` | #18，12/1 | `utf-8-sig` |

如果 dev.jsonl 被 Excel 或舊版記事本存成有 BOM 的檔，② 會直接報錯，④ 則能正常讀。

**問題出在規則，不是哪個人寫錯。**
- 0001 的目的是讓四個人平行開發、不必等上游。這背後真正的需求是：每一份共用資料只有一個負責人、一個入口。
- 但規則是用列舉寫的。三個函式只涵蓋線上問答這條路（chunks → 檢索 → 回答）。評估那條路（dev set → run 檔 → 算分）全靠檔案交接，沒有列出入口。
- 11/27 ② 要讀 dev set 時，④ 還沒有任何程式。照「改正確的地方」，讀檔函式應該寫進 ④；可是 ② 再去 import 它，又違反「只透過三個函式」。對清單以外的共用資料，唯一合規的做法就只剩自己寫一份。
- 平行開發時，使用資料的人常常比負責人先動工。只要規則不改，這種情況會一再發生。

TREC run 檔也是同樣的結構：② 的 `trec_lines`／`write_run` 負責寫，④ 的 `load_run` 負責讀。目前兩邊格式一致，只靠 eval/guidelines.md 和 PR 說明維持，沒有測試保證。哪天其中一邊改了，④ 會默默算出錯的分數，而且不會報錯。

**沒選的做法：**
- 兩份都留，只把編碼對齊：改動最小，但已經不一致過一次，以後還會再發生。
- ② 改成 import ④ 的函式：檢索模組反過來依賴評估模組，依賴方向不對。其實也不需要這樣做：② 的 `run_queries` 本來就只吃 `DevQuery`，真正需要讀檔的只有 `scripts/run_retrieval.py`，由它從 ④ 讀進來就好。
- 放寬成誰都可以 import 誰：會失去 0001 讓四人平行開發、各自 review 的好處。
- 把讀檔函式放進 schemas.py：schemas 只放型別，而且為了一個讀檔函式走一次改合約流程不划算。

## 代價
- AGENTS.md 的入口表要持續維護。新增共用資料時，要先決定負責人、開出入口。
- 負責人要早點提供入口；還沒提供時，使用的人要寫進別人的模組，並等對方 review。
- ② 要改 `scripts/run_retrieval.py` 和 `tests/test_runfile.py`，需要 ② 負責人 review。
- 多了一個跨模組的往返測試，② 或 ④ 改 run 檔格式時要一起更新。

## 待辦
- [x] 全員：同意這份決定（2026-12-04 群組討論）。
- [ ] ④：把 `load_queries` 搬到 `evaluation/queries.py`，從 `regrag.evaluation` 對外提供；`evaluation/__init__.py` 的說明目前還寫著「尚未實作」，一起更新。可以在 #18 順手做。
- [ ] ④ 開 PR、② review：刪掉 `runfile.load_queries`，`scripts/run_retrieval.py` 和 `tests/test_runfile.py` 改用 ④ 的入口。
- [x] AGENTS.md：「規則」第一條改成上面的原則和表格，補上 `scripts/` 是組裝層、以及「使用者先需要入口時寫進負責模組」這兩句；另加「讀寫共用資料前先查入口表」。
- [ ] ②／④：加往返測試，把 `trec_lines` 的輸出交給 `load_run` 讀，確認 qid、chunk_id、rank 都對得上。
- [x] 在 0001「決定」第一句後面註明「已由 0003 修改」。
