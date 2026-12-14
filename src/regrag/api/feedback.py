"""POST /feedback 的 body。只在 API 層用，不是模組間合約，所以不放 schemas.py。"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_COMMENT_CHARS = 500

# 👎 的原因，對應三種要分開查的問題：生成（答錯）、引用、拒答門檻
Reason = Literal["wrong_answer", "wrong_citation", "should_answer", "should_refuse", "other"]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # 被評分那次回答的 X-Request-ID
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    rating: Literal["up", "down"]
    reason: Reason | None = None
    comment: str | None = Field(default=None, max_length=MAX_COMMENT_CHARS)

    @field_validator("comment")
    @classmethod
    def _blank_comment_is_none(cls, value: str | None) -> str | None:
        return value or None

    @model_validator(mode="after")
    def _reason_only_for_down(self) -> "FeedbackRequest":
        if self.rating == "up" and self.reason is not None:
            raise ValueError("只有 rating='down' 可以附 reason")
        return self
