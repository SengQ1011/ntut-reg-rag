"""為每條校規產生學生可能的問法（doc2query），寫入 data/expansions.jsonl。

用法：
  uv run --env-file .env python scripts/gen_queries.py --backend gemini
  uv run python scripts/gen_queries.py --backend ollama --limit 10
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from regrag.ingest import load_chunks
from regrag.ingest.expand import (
    PROMPT_VERSION,
    build_prompt,
    fill_expansions,
    load_expansions,
    parse_queries,
    select_todo,
    write_expansions,
)
from regrag.llm.backends import Backend, make_client

DEFAULT_CHUNKS = Path("data/chunks.jsonl")
DEFAULT_OUT = Path("data/expansions.jsonl")


def _generate_one(
    client_complete: Callable[[str], str],
    prompt: str,
    retries: int,
    *,
    retry_delay: float = 1.0,
) -> list[str]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = client_complete(prompt)
            return parse_queries(raw, min_queries=3, max_queries=5)
        except Exception as exc:  # noqa: BLE001 - 允許重試 LLM 呼叫與 JSON 解析錯誤
            last_err = exc
            if attempt < retries and retry_delay > 0:
                time.sleep(retry_delay * (2**attempt))
    raise RuntimeError(f"連續 {retries + 1} 次產生失敗：{last_err}") from last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="產生 doc2query 問法檔")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--backend", choices=("gemini", "ollama"), default="gemini")
    parser.add_argument("--limit", type=int, default=0, help="本次最多產生 N 條（0 表示不限）")
    parser.add_argument("--retries", type=int, default=2, help="單條失敗時重試次數")
    parser.add_argument("--retry-delay", type=float, default=1.0, help="重試間隔基礎秒數")
    parser.add_argument("--no-resume", action="store_true", help="已有問法的條文也重新產生")
    parser.add_argument("--prune", action="store_true", help="移除既有檔案中不在 chunks 裡的紀錄")
    args = parser.parse_args()
    if args.retry_delay < 0:
        parser.error("--retry-delay 不可為負數")

    chunks = load_chunks(args.chunks)
    existing = load_expansions(args.out) if args.out.exists() else {}
    chunk_ids = {c.chunk_id for c in chunks}
    orphans = [cid for cid in existing if cid not in chunk_ids]
    if orphans:
        if not args.prune:
            parser.error(
                f"{args.out} 有 {len(orphans)} 筆不在 {args.chunks} 裡（例如 {orphans[0]}）；"
                "若確認要清除舊紀錄請加 --prune"
            )
        print(f"警告：移除 {len(orphans)} 筆不在 {args.chunks} 裡的舊紀錄", file=sys.stderr)
        existing = {cid: qs for cid, qs in existing.items() if cid in chunk_ids}

    backend: Backend = args.backend
    client = make_client(backend)
    model_name = getattr(client, "model", backend)
    todo = select_todo(chunks, existing, limit=args.limit, resume=not args.no_resume)

    print(
        f"model={model_name} prompt_version={PROMPT_VERSION} total={len(chunks)} todo={len(todo)}"
    )

    if orphans and not todo:
        rows = [(c.chunk_id, existing[c.chunk_id]) for c in chunks if c.chunk_id in existing]
        write_expansions(rows, args.out)
        written = len(rows)
    else:
        try:
            written = fill_expansions(
                chunks,
                existing,
                todo,
                lambda c: _generate_one(
                    client.complete, build_prompt(c), args.retries, retry_delay=args.retry_delay
                ),
                args.out,
                on_flush=lambda done: print(f"[{done}/{len(todo)}] 已寫入 {args.out}"),
            )
        except KeyboardInterrupt:
            print(f"\n中斷，已保留進度至 {args.out}")
            raise SystemExit(130) from None

    if todo:
        meta_path = args.out.with_suffix(".meta.json")
        meta = {
            "model": model_name,
            "prompt_version": PROMPT_VERSION,
            "generated": len(todo),
            "total": written,
        }
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    print(f"完成：共 {written} 條寫入 {args.out}（model={model_name}, prompt={PROMPT_VERSION}）")


if __name__ == "__main__":
    main()
