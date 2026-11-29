"""Gemini 後端，實作 LLMClient。"""

import os

from google import genai
from google.genai import types

from regrag.llm.parsing import LLMOutputError

TIMEOUT_MS = 60_000  # SDK 預設不逾時，不設的話卡住就永遠不回來
API_KEY_ENV = "GEMINI_API_KEY"


class GeminiClient:
    """呼叫 Gemini API。連線、逾時、額度用完等錯誤由 SDK 直接丟例外，不在這裡吞掉。

    api_key 不給時只讀環境變數 GEMINI_API_KEY，沒設就丟 ValueError。
    不交給 SDK 自己找 key：SDK 會優先用 GOOGLE_API_KEY，電腦上剛好有設（例如用過 gcloud）
    就會默默用錯 key。key 只交給 SDK，不存成屬性、不寫進 log。
    """

    def __init__(self, model: str, *, api_key: str | None = None) -> None:
        self.model = model
        self._client = genai.Client(
            api_key=_resolve_api_key(api_key),
            vertexai=False,  # 明確指定，不受 GOOGLE_GENAI_USE_VERTEXAI 等環境變數影響
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )

    def complete(self, prompt: str) -> str:
        """回傳模型輸出的原始文字；要求 JSON 輸出，但清理與驗證交給 parsing。"""
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        text = response.text or ""
        if _truncated(response):
            raise LLMOutputError("Gemini 輸出碰到長度上限被截斷", text)
        # 空回應（例如被安全過濾擋下）交給 parsing 丟 LLMOutputError，不會被當成拒答
        return text


def _resolve_api_key(api_key: str | None) -> str:
    if api_key is not None:
        if not api_key.strip():
            # 傳空字串給 SDK 會改用環境變數的 key；呼叫端留空時不可默默用掉它
            raise ValueError("api_key 不可為空字串；不給 key 請傳 None")
        return api_key.strip()
    env_key = os.environ.get(API_KEY_ENV, "").strip()
    if not env_key:
        raise ValueError(
            f"沒有設定環境變數 {API_KEY_ENV}。程式不會自動讀 .env，"
            "請用 `uv run --env-file .env ...` 執行（.env 的寫法見 .env.example）"
        )
    return env_key


def _truncated(response: types.GenerateContentResponse) -> bool:
    candidates = response.candidates or []
    return bool(candidates) and candidates[0].finish_reason == types.FinishReason.MAX_TOKENS
