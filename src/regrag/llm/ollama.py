"""Ollama 後端，實作 LLMClient。用標準函式庫打本機 HTTP API，不多裝套件。"""

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from regrag.llm.parsing import LLMOutputError

DEFAULT_HOST = "http://localhost:11434"
TIMEOUT_S = 120  # 第一次呼叫要把模型載進 VRAM，比 Gemini 給寬一點
NUM_CTX = 4096  # 硬體門檻表在 context 4096 下量；prompt 約 2,500 token + 回答 300 token
_NS = 1e9


class OllamaError(RuntimeError):
    """連不到 Ollama、模型沒 pull、逾時等錯誤。訊息裡附上怎麼修。"""


class OllamaUnavailableError(OllamaError):
    """連不到 Ollama 或回應逾時。服務恢復後原樣重送就可能成功；
    模型沒 pull 這類要人處理的錯誤不屬於這裡。"""


class OllamaContextOverflowError(OllamaError):
    """prompt 超過 num_ctx。Ollama 預設會默默截掉 prompt 前段（連回答規則一起），所以請求一律帶
    truncate=false，讓它改成報錯。prompt_tokens 是 Ollama 回報的實際長度，讀不到時為 None。"""

    def __init__(self, message: str, prompt_tokens: int | None) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens


# Ollama 0.40 的訊息：request (5707 tokens) exceeds the available context size (4096 tokens), ...
_OVERFLOW_RE = re.compile(r"exceeds the available context size")
_REQUEST_TOKENS_RE = re.compile(r"request \((\d+) tokens\)")


@dataclass(frozen=True)
class OllamaResult:
    """一次呼叫的輸出與 Ollama 回報的計時（秒）。硬體實測 scripts/bench_llm.py 會用到。"""

    text: str
    prompt_tokens: int
    prompt_eval_s: float  # 讀完 prompt 的時間，約等於首字延遲
    output_tokens: int
    eval_s: float
    load_s: float  # 模型載入時間；模型已在 VRAM 時接近 0
    total_s: float
    # "stop" 正常結束；"length" 代表碰到長度上限被截斷。舊版 Ollama 沒這欄就是 ""
    done_reason: str = ""

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.eval_s if self.eval_s > 0 else 0.0


@dataclass(frozen=True)
class LoadedModel:
    """/api/ps 的一筆：目前載入記憶體的模型。vram_bytes == size_bytes 代表 100% 在 GPU。"""

    name: str
    size_bytes: int
    vram_bytes: int
    context_length: int

    @property
    def gpu_fraction(self) -> float:
        return self.vram_bytes / self.size_bytes if self.size_bytes > 0 else 0.0


class OllamaClient:
    """呼叫 Ollama /api/generate。關 thinking、要求 JSON；清理與驗證交給 parsing。"""

    def __init__(self, model: str, *, host: str = DEFAULT_HOST, timeout_s: float = TIMEOUT_S):
        if not host.startswith(("http://", "https://")):
            raise ValueError(f"Ollama host 要以 http:// 或 https:// 開頭，收到 {host!r}")
        self.model = model
        self._host = host.rstrip("/")
        self._timeout_s = timeout_s

    def complete(self, prompt: str) -> str:
        """被截斷的輸出可能是思考到一半的草稿 JSON，不能當答案，丟 LLMOutputError。"""
        result = self.complete_with_stats(prompt)
        if result.done_reason == "length":
            raise LLMOutputError("Ollama 輸出碰到長度上限被截斷", result.text)
        return result.text

    def complete_with_stats(self, prompt: str) -> OllamaResult:
        data = self._post_generate(prompt)
        return OllamaResult(
            text=data.get("response") or "",
            prompt_tokens=data.get("prompt_eval_count", 0),
            prompt_eval_s=data.get("prompt_eval_duration", 0) / _NS,
            output_tokens=data.get("eval_count", 0),
            eval_s=data.get("eval_duration", 0) / _NS,
            load_s=data.get("load_duration", 0) / _NS,
            total_s=data.get("total_duration", 0) / _NS,
            done_reason=data.get("done_reason", ""),
        )

    def loaded_models(self) -> list[LoadedModel]:
        """等同 ollama ps。"""
        models = self._request_json("/api/ps").get("models", [])
        return [
            LoadedModel(
                name=m.get("name", ""),
                size_bytes=m.get("size", 0),
                vram_bytes=m.get("size_vram", 0),
                context_length=m.get("context_length", 0),
            )
            for m in models
        ]

    def server_version(self) -> str:
        return str(self._request_json("/api/version").get("version", ""))

    def _post_generate(self, prompt: str) -> dict[str, Any]:
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "truncate": False,  # 超過 num_ctx 時報錯，不要默默截掉 prompt 前段
            "options": {"num_ctx": NUM_CTX},
        }
        return self._request_json("/api/generate", body)

    def _request_json(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """body 為 None 時送 GET，否則 POST JSON。回應不是 JSON 或帶 error 欄位就丟 OllamaError。"""
        request = urllib.request.Request(
            f"{self._host}{path}",
            data=json.dumps(body).encode("utf-8") if body is not None else None,
            headers={"Content-Type": "application/json"},
            method="GET" if body is None else "POST",
        )
        raw = self._send(request)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise OllamaError(f"Ollama 回的不是 JSON：{raw[:200]!r}") from e
        if "error" in data:
            raise OllamaError(f"Ollama 回報錯誤：{data['error']}")
        return data

    def _send(self, request: urllib.request.Request) -> str:
        """送出請求並回傳 body 文字；各種失敗都換成附上修法的 OllamaError。"""
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as e:  # 要排在 URLError 前面（它是 URLError 的子類別）
            message = _error_message(e.read().decode("utf-8", errors="replace"))
            if _OVERFLOW_RE.search(message):
                raise _overflow_error(message) from e
            raise OllamaError(
                f"Ollama 回 HTTP {e.code}：{message}"
                f"（模型不存在的話請先執行 ollama pull {self.model}）"
            ) from e
        except urllib.error.URLError as e:
            raise OllamaUnavailableError(
                f"連不到 Ollama（{self._host}）：{e.reason}。請確認 Ollama 已啟動"
            ) from e
        except TimeoutError as e:
            raise OllamaUnavailableError(f"Ollama 回應逾時（超過 {self._timeout_s} 秒）") from e


def _overflow_error(message: str) -> OllamaContextOverflowError:
    match = _REQUEST_TOKENS_RE.search(message)
    tokens = int(match.group(1)) if match else None
    size = f"（{tokens} token）" if tokens is not None else ""
    return OllamaContextOverflowError(
        f"prompt{size}超過 num_ctx {NUM_CTX}，Ollama 拒絕處理（{message}）。"
        "請減少檢索筆數 k，或檢查是否有過長的條文",
        tokens,
    )


def _error_message(body: str) -> str:
    """Ollama 的錯誤 body 通常是 {"error": "..."}；不是的話原樣回傳。"""
    try:
        return str(json.loads(body)["error"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return body.strip()
