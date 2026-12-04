# 0001 介面合約與 walking skeleton

日期：2026-11-23

## 決定
四個模組只透過 `src/regrag/schemas.py` 的型別與三個函式（load_chunks / search / answer）互叫。（已由 [0003](0003-shared-data-owner-entry.md) 修改：改成每種共用資料由負責模組提供入口。）
先用假資料把整條流程接通（11/25），再各自加厚。

## 原因
四人平行開發，不必等上游的真資料；最後一天才第一次整合的風險太高。

## 代價
合約一旦要改，四個模組都可能受影響，所以改動要四人 review。
