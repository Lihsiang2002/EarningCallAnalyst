# EarningCallAnalyst（美股法說會語氣轉折與避雷雷達 V1）

一套以「**10 年歷史基準線 ＋ 嚴格因果 240 場分位 ＋ 繁體中文白話原句解讀**」為核心的美股法說會語氣分析系統。

## 核心設計原則
1. **零未來洩漏（Strict Point-in-Time）**：所有自身近 4 季基線與全市場過去 240 場 PR 值皆嚴格限定於早於事件日（`< call_date`）之歷史場次。
2. **兩階段解耦架構**：
   - **Stage 1（評分與向量引擎）**：鎖定去識別化 `extract_v2.yaml` + `gpt-4o-mini` 固定快照 + `text-embedding-3-small`，確保與 4,412 場歷史基準完全一致。
   - **Stage 2（白話解讀 AI）**：只讀本季＋上季確定性 JSON 與還原後之真實英文原句，產出繁體中文研究簡報卡並永久快取。
3. **瘦身版雙後端資料庫**：透過 SQLAlchemy 同時支援本機 **SQLite** 與雲端 **Supabase PostgreSQL**；不將完整逐字稿原文存入雲端資料庫，整顆 DB 控制在 35 MB 以內。

## 快速開始（Phase 1：本機資料庫遷移與驗證）

```powershell
# 1. 複製環境變數範本（Phase 1 歷史遷移全程離線，不消耗任何 API 費用）
Copy-Item .env.example .env

# 2. 一次性將母專案 4,412 場歷史特徵與向量匯入本機 SQLite
..\.venv\Scripts\python.exe -m scripts.migrate_history

# 3. 執行 Phase 1 自動化測試（零 API 費用）
..\.venv\Scripts\pytest.exe tests/
```
