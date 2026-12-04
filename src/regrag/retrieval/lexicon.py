"""② 校務詞庫（userdict）：自己寫的詞典比對與口語查詢擴展，不依賴 Jieba。

詞庫只影響建索引／查詢用的詞，不會改動 Chunk.text。兩種用途：

1. 校務詞（三字以上、含漢字）：bigram 只能表示兩字，像「加退選」「二分之一」這種長詞會被拆散。
   斷詞時把文中出現的校務詞整個加成一個額外的詞，讓完整詞比對拿到較高分。
   兩字以下的詞 bigram 已經涵蓋；純英數的詞（toeic、550）基本斷詞已經整段切成一個詞。
   這兩種都不收，避免同一個詞被算兩次。
2. 口語對照（只用在查詢端）：學生說「被當」，條文寫「不及格」。查詢含左邊的詞時，
   把右邊的校規用詞接在查詢後面再斷詞。條文用詞不同要靠這裡解決，不是改資料。

檔案格式（UTF-8，一行一筆，# 開頭為註解）：
    加退選
    被當 => 不及格
    當兵 => 兵役 服役
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from regrag.retrieval.bm25 import Tokenizer, bigram_tokenize, has_cjk, normalize

SYNONYM_SEP = "=>"
MIN_TERM_LEN = 3  # 兩字以下 bigram 已涵蓋


def _is_term(word: str) -> bool:
    """可以當校務詞：至少三字且含漢字（純英數基本斷詞已涵蓋）。"""
    return len(word) >= MIN_TERM_LEN and has_cjk(word)


DEFAULT_PATH = Path(__file__).with_name("userdict.txt")

# 查詢時拿掉的問句用語。學生問句裡的「什麼」「可以」「需要」在條文中也常出現，
# 但和問題主旨無關，會把不相關的條文拉上來。長的放前面，避免「可不可以」先被「可以」切掉。
# 不放「了」「你」「他」「它」這類單字，以免拆壞「了解」「其他」等詞。
QUESTION_WORDS: tuple[str, ...] = (
    "什麼時候",
    "可不可以",
    "能不能",
    "會不會",
    "是不是",
    "怎麼辦",
    "什麼",
    "怎麼",
    "哪裡",
    "如果",
    "請問",
    "是否",
    "可以",
    "需要",
    "還能",
    "我們",
    "嗎",
    "呢",
    "吧",
    "我",
)


@dataclass(frozen=True)
class Lexicon:
    terms: frozenset[str] = frozenset()  # 校務詞（normalize 後，皆符合 _is_term）
    # 口語詞 → 校規用詞（皆 normalize 後）
    synonyms: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def max_len(self) -> int:
        return max((len(t) for t in self.terms), default=0)


def parse_lexicon(lines: list[str]) -> Lexicon:
    terms: set[str] = set()
    synonyms: dict[str, tuple[str, ...]] = {}
    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if SYNONYM_SEP in line:
            left, right = (s.strip() for s in line.split(SYNONYM_SEP, 1))
            targets = tuple(normalize(t) for t in right.split())
            if not left or not targets:
                raise ValueError(f"詞庫第 {lineno} 行格式錯誤：{raw!r}")
            synonyms[normalize(left)] = synonyms.get(normalize(left), ()) + targets
            # 校規用詞本身若夠長，也當校務詞
            terms.update(t for t in targets if _is_term(t))
        elif len(line.split()) != 1:
            raise ValueError(f"詞庫第 {lineno} 行一行只能放一個詞：{raw!r}")
        elif _is_term(normalize(line)):
            terms.add(normalize(line))
    return Lexicon(terms=frozenset(terms), synonyms=synonyms)


def load_lexicon(path: str | Path = DEFAULT_PATH) -> Lexicon:
    return parse_lexicon(Path(path).read_text(encoding="utf-8").splitlines())


def find_terms(text: str, lexicon: Lexicon) -> list[str]:
    """回傳文中出現的所有校務詞（可重疊；出現幾次回傳幾次，tf 才正確）。"""
    s = normalize(text)
    found: list[str] = []
    for i in range(len(s)):
        for n in range(MIN_TERM_LEN, min(lexicon.max_len, len(s) - i) + 1):
            if s[i : i + n] in lexicon.terms:
                found.append(s[i : i + n])
    return found


def make_tokenizer(lexicon: Lexicon, base: Tokenizer = bigram_tokenize) -> Tokenizer:
    """基本斷詞 ＋ 文中出現的校務詞。建索引和查詢必須用同一個。"""

    def tokenize(text: str) -> list[str]:
        return base(text) + find_terms(text, lexicon)

    return tokenize


def strip_question_words(query: str, words: tuple[str, ...] = QUESTION_WORDS) -> str:
    """把問句用語換成空白（不是直接刪掉，避免前後兩個字被接成一個不存在的兩字詞）。"""
    for w in sorted(words, key=len, reverse=True):
        query = query.replace(w, " ")
    return query


def make_query_rewriter(lexicon: Lexicon) -> Callable[[str], str]:
    """正式版的查詢改寫：口語擴展 ＋ 拿掉問句用語。只用在查詢端。

    擴展用原始問句比對（「被當了」裡的口語詞不能先被拿掉），擴展出來的校規用詞接在
    拿掉問句用語之後的問句後面。
    """
    expand = make_expander(lexicon)

    def rewrite(query: str) -> str:
        expanded = expand(query)
        extra = expanded[len(query) :]  # make_expander 只會在原句後面接詞
        return strip_question_words(query) + extra

    return rewrite


def make_expander(lexicon: Lexicon) -> Callable[[str], str]:
    """查詢含口語詞時，把對應的校規用詞接在後面。只用在查詢端，不用在條文。

    擴展出來的詞會去重：「被當掉」同時命中「被當」和「當掉」，「不及格」只接一次，
    否則它的權重會變成兩倍。
    已知限制：用子字串比對，「我當了助教」也會補上「不及格」。等 dev set 失敗題再決定
    要加邊界判斷還是拿掉容易誤判的詞。
    """

    def expand(query: str) -> str:
        q = normalize(query)
        hits = (t for word, targets in lexicon.synonyms.items() if word in q for t in targets)
        extra = list(dict.fromkeys(hits))
        return " ".join([query, *extra]) if extra else query

    return expand
