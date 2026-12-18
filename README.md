# EarningCallAnalyst（美股法說會語氣轉折與避雷雷達 V1）

一套以「**10 年歷史基準線 ＋ 嚴格因果 240 場分位 ＋ 繁體中文白話原句解讀**」為核心的美股法說會語氣分析系統。

## 核心設計原則
1. **零未來洩漏（Strict Point-in-Time）**：所有自身近 4 季基線與全市場過去 240 場 PR 值皆嚴格限定於早於事件日（`< call_date`）之歷史場次。
2. **兩階段解耦架構**：
   - **Stage 1（評分與向量引擎）**：鎖定去識別化 `extract_v2.yaml` + `gpt-4o-mini-2024-07-18` + `text-embedding-3-small`，確保與 4,412 場歷史基準完全一致。
   - **Stage 2（白話解讀 AI）**：只讀本季＋上季確定性 JSON 與還原後之真實英文原句，產出繁體中文研究簡報卡並永久快取。
3. **瘦身版雙後端資料庫**：透過 SQLAlchemy 同時支援本機 **SQLite** 與雲端 **Supabase PostgreSQL**；不將完整逐字稿原文存入雲端資料庫，整顆 DB 控制在 40 MB 左右。

## 本機快速啟動

```powershell
# 1. 啟動網頁介面（Streamlit Public Beta）
cd earnings_radar
..\.venv\Scripts\streamlit.exe run ui/app.py

# 2. 每日增量收集新法說會（需於 .env 設定 TRANSCRIPT_PROVIDER 與 TRANSCRIPT_API_KEY）
..\.venv\Scripts\python.exe -m scripts.daily_ingest --provider alpha_vantage --year 2025 --quarter 2 --symbols AAPL NVDA --dry-run

# 3. 執行全套自動化測試（零外部 API 費用）
..\.venv\Scripts\pytest.exe tests/
```

## 上雲公開部署清單（US$0 免費層起跑）
1. **Supabase（PostgreSQL 免費層 500 MB）**：建專案後取得連線字串，設為 `DATABASE_URL`，在本機跑一次 `python -m scripts.migrate_history` 即完成雲端建庫。
2. **GitHub Actions**：於 Repository Secrets 填入 `DATABASE_URL`、`OPENAI_API_KEY`、`TRANSCRIPT_PROVIDER`、`TRANSCRIPT_API_KEY`，啟用 `.github/workflows/daily_ingest.yml` 每日自動收集。
3. **Streamlit Community Cloud**：連結此 GitHub Repo、指定主檔 `ui/app.py` 並填入相同 Secrets（外加可選 `PASTE_PASSCODE`），即可取得公開網址。
