"""介面合約。四個模組之間只透過這裡的型別互傳資料。

改動這個檔案要開 PR，PR 說明列出影響哪些模組，至少一位受影響模組的負責人 approve 才能 merge。

時間欄位的約定：
- 所有 latency_ms 都是牆鐘時間（time.perf_counter() 前後相減 × 1000），單位毫秒。
- 量測範圍以各欄位註解為準；不同欄位量的區段是巢狀的，不是相加的。
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


class _Contract(BaseModel):
    """所有合約型別的基底。JSON 多出不認識的欄位（例如拼錯字）直接報錯，不會默默丟掉。"""

    model_config = ConfigDict(extra="forbid")


class Chunk(_Contract):
    """① 產出，一條條文 = 一個 chunk。附表、附件 MVP 不收。"""

    # "{doc_id}#art{n}"。n 一律用阿拉伯數字，「之一」寫成 -1：
    # 第12條 → "ntut-academic-regulations#art12"
    # 第12-1條、第十二條之一 → "ntut-academic-regulations#art12-1"
    # 沒有「第N條」的要點以最上層「一、」為單位，同樣用 art
    # 第三點 → "ntut-leave-guidelines#art3"
    # ④ 標 qrels 時手寫的也是這個 id，兩邊轉法必須一致。
    # "-" 只表示「之N」
    # "{doc_id}#art{n}.p{m}" 預留給之後切項款用
    # 例如 "ntut-academic-regulations#art12.p2" 是第12條第2項
    # MVP 不產生 .p，第2項併在 #art12 裡
    chunk_id: str
    # 法規代碼用英文命名，對應 data/manifest.csv
    # 同法規多版本用不同 doc_id，chunk_id 才不重複
    # 例如 "csie-study-rules-112"
    doc_id: str
    doc_title: str  # 法規全名，照原文。③ 組引用時顯示
    # 照原文寫法，例如 "第12條"、"第十二條之一"；給人看，機器比對用 chunk_id
    # 去掉條號內的空白，要點的「三、」寫成 "第三點"
    article_no: str
    # 條文內容，不含「第N條」或「三、」標題。不改字：只允許去頭尾空白、把 PDF 排版換行接起來；
    # 不可改字、全半形轉換、刪標點、刪項款編號。用詞不同要靠 ② 的詞庫解決，不是改資料。
    text: str
    source_url: HttpUrl  # 原文網頁或 PDF 連結。③ 組引用時給使用者點
    office: str  # 發布單位，例如 教務處／學務處／資工系。MVP 只給網頁顯示用
    amended_date: date | None  # 文件上寫的最後修正日期；沒寫就填 null（欄位不可省略）
    # 適用入學學年度，自由文字，例如 "113學年度起入學"；無分版本填 null。
    # ③ 放進 prompt 讓 LLM 判斷版本；② 不拿來篩選。
    applies_to: str | None
    # 這條切自哪一份原始快照，等於 data/manifest.csv 的 sha256。
    # 擷取時間等其他快照資訊用它去 manifest 查。
    raw_sha256: str
    # 篇名與章名照原文，中間空一格，有篇無章只填篇名
    # 例如 "第二篇 大學部 第六章 轉學"，無篇章填 null
    # 同一章名會出現在不同篇，篇名用來分辨學制
    # text 不含篇章前綴
    chapter: str | None = None
    # 本條引用的其他條的 chunk_id
    # 依出現順序、不重複，沒有引用為 []
    # 只放有收錄的條文，未收錄的不放
    # 引用到項款時填所屬的條，第12條第2項填 #art12
    refs: list[str] = Field(default_factory=list)


class Hit(_Contract):
    """② 產出的單筆檢索結果。"""

    chunk_id: str  # 等於 chunk.chunk_id；④ 輸出 TREC run 檔用
    # 越大越相關。尺度依 retriever 而定（BM25 沒有上限），不同 retriever 的分數不可互相比較。
    score: float
    rank: int  # 從 1 開始，必須等於它在 RetrievalResult.hits 中的位置 + 1
    # 命中的整條 chunk，由 ② 從建索引時用的同一份 chunks 帶出。
    # ③ 直接用它組 prompt 與引用，不要自己另外 load_chunks()，以免兩邊版本不一致。
    chunk: Chunk


class QueryTerm(_Contract):
    """② 實際拿去算 BM25 分數的一個查詢詞（網頁除錯模式用）。

    照實回傳，不過濾也不美化：「學最」這種 bigram 也有參與計分。要不要淡化顯示由前端決定。
    """

    term: str  # normalize 後的詞（全形轉半形、轉小寫）
    # query：原始查詢斷詞就有；synonym：只出現在口語擴展補上的那段
    source: Literal["query", "synonym"]
    # char：漢字單字；bigram：相鄰兩漢字；lexicon：校務詞庫的詞（三字以上）；ascii：英數
    kind: Literal["char", "bigram", "lexicon", "ascii"]
    count: int  # 這個詞在查詢斷詞結果裡出現幾次（BM25 每次都算）
    df: int  # 命中幾條條文；0 代表索引裡沒有，對分數沒貢獻
    idf: float  # 和 BM25 計分用同一個 idf()


class RetrievalResult(_Contract):
    """② search() 的回傳值。"""

    query: str  # 原樣回傳呼叫端給的查詢字串
    # MVP 只有 bm25。baseline、調參變體的名稱記在 ④ 的 run 檔，不在這裡。
    retriever: Literal["bm25", "dense", "hybrid"]
    hits: list[Hit]  # 依 rank 由小到大排序，最多 k 筆
    # 查詢斷詞結果：照第一次出現的順序、去重（重複次數記在 count）。
    # 舊的 RetrievalResult（例如舊 request log）沒有這個欄位，讀回來是空 list。
    query_terms: list[QueryTerm] = Field(default_factory=list)
    # 只量 search() 本身：從函式被呼叫到回傳，單位毫秒。
    # 若第一次呼叫時才載入索引，載入時間也算在內（所以第一筆會特別慢）。
    # 用途：Answer.latency_ms − 這個值 ≈ 生成那段的時間。
    latency_ms: float


class Citation(_Contract):
    """③ 產出的單筆引用。欄位由 ③ 從對應的 hit.chunk 複製，讓網頁不用回頭翻 hits。"""

    chunk_id: str  # 必須出現在同一個 Answer 的 retrieval.hits 裡（引用只能來自檢索結果）
    doc_title: str
    article_no: str
    source_url: HttpUrl


RefusalReason = Literal["no_hits", "llm_refused"]


class Answer(_Contract):
    """③ answer() 的回傳值，也是 request log 每一行的內容。"""

    query: str
    answer: str  # 給使用者看的回答；拒答時放向使用者說明查無規定的文字
    citations: list[Citation]
    # True 只代表「校規裡查無相關規定」。LLM 逾時、輸出解析失敗等系統錯誤一律丟例外，
    # 不可標成 refused，否則拒答率會被灌水。
    # refused=True 時 citations 必須為空；refused=False 時至少要有一筆引用（下方會檢查）。
    refused: bool
    # 拒答原因，refused=True 時必填、refused=False 時必須是 None（下方會檢查）：
    # - "no_hits"：檢索 0 筆命中，沒有呼叫 LLM
    # - "llm_refused"：LLM 看過檢索到的條文後回 refused
    # 系統沒有分數門檻，所以沒有 "below_threshold" 這種原因。
    refusal_reason: RefusalReason | None = None
    model: str  # "qwen3:8b"、"gemini-..."
    retrieval: RetrievalResult  # 這次回答用的檢索結果，原樣保留
    # 量 answer() 端到端：從函式被呼叫到回傳，單位毫秒。
    # 包含 search()、組 prompt、LLM 生成、解析輸出與引用檢查；
    # 不含 FastAPI／網頁的傳輸時間。kickoff「300 token 回答 20 秒內」的門檻就是看這個值。
    latency_ms: float

    @model_validator(mode="after")
    def _refused_consistent(self) -> "Answer":
        if self.refused and self.citations:
            raise ValueError("refused=True 時 citations 必須為空")
        if not self.refused and not self.citations:
            raise ValueError("refused=False 時至少要有一筆引用")
        if self.refused != (self.refusal_reason is not None):
            raise ValueError("refused=True 若且唯若 refusal_reason 不是 None")
        return self


class DevQuery(_Contract):
    """④ 管理的評估題目（dev set／holdout）。出題規則見 eval/guidelines.md。"""

    qid: str  # ④ 編號，例如 "dev-001"。凍結後不可改號，qrels 與 run 檔都靠它對應
    query: str  # 出題者寫的原句，凍結後不改字
    author: str  # 出題者，雙人標註時用來找人
    source: Literal["self", "faq", "forum"]  # dev set 都是 self；faq／forum 給 holdout 用
    # 題型，對應 guidelines 的五種：直接問／口語問法／要兩條以上／版本相關／無解
    qtype: Literal["direct", "colloquial", "multi", "version", "unanswerable"]
    # false = 校規沒有規定、應拒答，qrels 裡不能有這題。必須和 qtype 一致（下方會檢查）
    answerable: bool
    note: str = ""  # 選填，例如標註時的爭議

    @model_validator(mode="after")
    def _answerable_matches_qtype(self) -> "DevQuery":
        if self.answerable == (self.qtype == "unanswerable"):
            raise ValueError("answerable=False 若且唯若 qtype='unanswerable'")
        return self
