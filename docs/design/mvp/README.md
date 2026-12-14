# MVP 設計稿（畫板匯出）

從視覺原型畫布「MVP（現有功能）」頁匯出的 8 張畫板，給 `docs/frontend-history-spec.md` 對照用。
線上版（可以互動、切深色模式、播動畫）：https://claude.ai/artifact/51deffffcJwqTqmwG8jUi1

- 匯出日期：2026-12-04。畫板之後如果有改，這裡要重新匯出，兩邊才會一致。
- 這些檔案**不能直接在瀏覽器打開執行**（需要畫布的執行環境），當原始碼讀：
  - 版面、字級、間距、圓角：每個元素的 `style="…"`。
  - 共用樣式、hover、動畫 keyframes、淺色／深色顏色值：`<helmet><style>` 裡（`.th{…}` 是淺色，`.th.dk{…}` 是深色）。
  - `{{ … }}`、`<sc-if>`、`<sc-for>`：原型的模板語法。
  - 最下面的 `<script data-dc-script>`：原型的互動邏輯，只當行為參考，不要照抄。
- 畫面上的法規名稱、條號、條文、日期、秒數都是示意，不是真資料。
- 原型的深色模式是加在最外層的 `.th` 上；正式實作要加在 `<html>` 上（見規格 §3.2）。

| 檔案 | 畫面 |
|---|---|
| `M-Empty.dc.html` | 桌機・空白（第一次進來） |
| `M-Loading.dc.html` | 桌機・生成中 |
| `M-Answer.dc.html` | 桌機・回答完成 |
| `M-Refused.dc.html` | 桌機・拒答 |
| `M-Refused-Docs.dc.html` | 桌機・拒答＋收錄的法規（側邊抽屜） |
| `M-Error.dc.html` | 桌機・錯誤（可重試） |
| `M-Mobile.dc.html` | 手機・回答完成（含題目導覽） |
| `M-Mobile-Docs.dc.html` | 手機・拒答＋收錄的法規（底部面板） |
