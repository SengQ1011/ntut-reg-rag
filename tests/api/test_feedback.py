"""POST /feedback：👍👎 寫進 request log，用 request_id 對回那次回答。"""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient

from regrag.api.feedback import MAX_COMMENT_CHARS

MakeSteps = Callable[..., Any]
MakeClient = Callable[..., TestClient]

RID = "0123456789abcdef0123456789abcdef"


def test_feedback_up_is_logged(make_steps: MakeSteps, make_client: MakeClient, read_log) -> None:
    resp = make_client(make_steps()).post("/feedback", json={"request_id": RID, "rating": "up"})

    assert resp.status_code == 204
    (record,) = read_log()
    assert record["type"] == "feedback"
    assert record["request_id"] == RID  # 和那次回答同一個 id，grep 一次就能找到兩行
    assert record["rating"] == "up"
    assert record["reason"] is None
    assert record["comment"] is None


def test_feedback_down_with_reason_and_comment(
    make_steps: MakeSteps, make_client: MakeClient, read_log
) -> None:
    body = {
        "request_id": RID,
        "rating": "down",
        "reason": "wrong_citation",
        "comment": "  應該是第28條  ",
    }
    resp = make_client(make_steps()).post("/feedback", json=body)

    assert resp.status_code == 204
    (record,) = read_log()
    assert (record["rating"], record["reason"], record["comment"]) == (
        "down",
        "wrong_citation",
        "應該是第28條",
    )


@pytest.mark.parametrize(
    "body",
    [
        {"request_id": RID},
        {"request_id": "not-an-id", "rating": "up"},
        {"request_id": RID, "rating": "meh"},
        {"request_id": RID, "rating": "down", "reason": "boring"},
        {"request_id": RID, "rating": "up", "reason": "wrong_answer"},
        {"request_id": RID, "rating": "down", "comment": "x" * (MAX_COMMENT_CHARS + 1)},
        {"request_id": RID, "rating": "up", "extra": 1},
    ],
)
def test_feedback_rejects_bad_body(
    make_steps: MakeSteps, make_client: MakeClient, read_log, body: dict
) -> None:
    resp = make_client(make_steps()).post("/feedback", json=body)

    assert resp.status_code == 422
    assert read_log() == []


def test_blank_comment_becomes_none(
    make_steps: MakeSteps, make_client: MakeClient, read_log
) -> None:
    make_client(make_steps()).post(
        "/feedback", json={"request_id": RID, "rating": "down", "comment": "   "}
    )
    assert read_log()[0]["comment"] is None
