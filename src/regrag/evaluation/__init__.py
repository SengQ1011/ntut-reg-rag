"""④ 評估：讀題目（load_queries）、算 Recall@5／MRR／nDCG@10（run_eval）、
回歸檢查（regression）、雙人標註一致性（agreement）。"""

from regrag.evaluation.queries import load_queries

__all__ = ["load_queries"]
