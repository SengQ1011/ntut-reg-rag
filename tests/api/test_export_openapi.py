"""scripts/export_openapi.py：前端用它產生 TypeScript 型別，路徑與 schema 要齊全。"""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "export_openapi.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_openapi_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_writes_openapi_with_all_endpoints_and_schemas(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "openapi.json"
    assert _load_script().main([str(out)]) == 0

    spec = json.loads(out.read_text(encoding="utf-8"))
    assert {"/ask", "/ask/stream", "/feedback"} <= set(spec["paths"])
    schemas = spec["components"]["schemas"]
    assert {"Answer", "RetrievalResult", "AskRequest", "FeedbackRequest"} <= set(schemas)


def test_does_not_depend_on_backend_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CI 或組員的環境變數設錯也要能產生型別；型別跟用哪個 backend 無關。"""
    monkeypatch.setenv("REGRAG_BACKEND", "not-a-backend")
    assert _load_script().main([str(tmp_path / "openapi.json")]) == 0


def test_output_is_stable(tmp_path: Path) -> None:
    """排序固定，型別檔才不會每次產生都有 diff。"""
    script = _load_script()
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    script.main([str(first)])
    script.main([str(second)])
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
