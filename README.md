# MoonshotEditor V2

為台灣中文 Vtuber 直播接案剪輯師打造的 **單一人工閘門（Single-Gate Review）** 直播精華管線與 Premiere Pro 2024 直連工具。

## 核心特色

- **單一人工閘門（Single-Gate Review）**：
  - **前段 100% 全自動**：自動偵測同目錄 `.live_chat.json` 與計算 `chat_offset_sec`、Auto-Layout 自動偵測遊戲區與 Live2D 臉部框、本機 GPU ASR、15 分鐘重疊 Map-Reduce 話題掃描、480p 代理短片驗證與例外標記。
  - **唯一人工閘門（Clip Review 2.0）**：在同一個網頁介面完成挑片、微調剪點、**Exception-Only 例外把關**（低信心字幕／未確定說話者／裁切警告／10 秒未知說話者命名），最後按單一按鈕 **「確認並送進 Premiere」**。
  - **後段 100% 全自動交付**：只對勾選片段渲染 `-14 LUFS` MP4、分軌繁體 SRT、OpenTimelineIO (`.otio`)，並透過 **Premiere Pro 2024 CEP + ExtendScript Bridge** 自動建序列、排剪點與標記。
- **RTX 3060 12GB 本機優先、零額度壓力**：
  - 不依賴 Claude Code，也不耗費 Antigravity 週額度做長文掃描；預設本機執行（自動偵測 SenseVoice / faster-whisper 與本機 Ollama，亦保留選用 `GEMINI_API_KEY` 介面）。
- **OrangeLink 原生相容**：內建 `orangelink-extension.json`（Protocol 1），可直接在 OrangeLink 擴充套件加入本專案資料夾。

## 快速開始

```powershell
cd MoonshotEditor
python -m moonshot.cli check

# 1. 前段全自動分析（可透過 --workdir 或 config.json 的 scratch_dir 指定暫存路徑）
python -m moonshot.cli analyze --video "D:\Streams\20260101\stream.mp4" --workdir "D:\Work\20260101_run"

# 2. 開啟唯一人工閘門（Clip Review 2.0）
python -m moonshot.cli review --workdir "D:\Work\20260101_run"
```

## 安裝 Premiere Pro 2024 CEP Bridge 面板

1. 將專案內的 `moonshot\bridge\cep_panel` 建立連結（或複製）至：
   `%APPDATA%\Adobe\CEP\extensions\com.moonshoteditor.premiere`
2. 開啟 CEP 除錯模式（允許載入未簽章本機面板）：在登錄檔 `HKEY_CURRENT_USER\Software\Adobe\CSXS.11`（與 `CSXS.12`）新增字串值 `PlayerDebugMode = 1`。
3. 重新啟動 Premiere Pro 2024，於 **視窗 > 擴充功能 > MoonshotEditor Bridge** 開啟面板即可自動連線 Clip Review 2.0。
