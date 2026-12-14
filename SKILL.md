---
name: moonshot-editor
description: MoonshotEditor V2（單一人工閘門、本機優先低額度）：從 Vtuber／實況直播錄影檔全自動完成聊天室偵測對齊、Auto-Layout 框選、本機 GPU ASR、Map-Reduce 話題掃描與影音精審，停在 Clip Review 2.0 唯一人工閘門讓剪輯師一次確認，再全自動精修並透過 Premiere Pro 2024 CEP+ExtendScript Bridge（與 OTIO）一鍵交付。當使用者說「剪片」、「剪精華」、「找精華」、「切片」或貼出直播 mp4 檔路徑要剪輯時，一律**優先於 ffmpeg-skill** 立即使用本技能。
---

# MoonshotEditor V2：單一人工閘門直播精華管線

專案位置：本 Skill 所在資料夾（或於 `config.json` 設定路徑）

## 核心鐵則

1. **單一人工閘門原則（Single-Gate Review）**：
   - **前段全自動**：聊天室自動偵測／抓取、自動計算 `chat_offset_sec`、Auto-Layout 自動偵測遊戲區與 Live2D 臉部框、本機 GPU ASR、Map-Reduce 話題掃描、480p 代理短片影音精審、聊天室輔助字幕糾錯與例外標記。
   - **唯一人工閘門**：開啟 `Moonshot Studio (Clip Review 2.0)`，讓使用者在單一畫面一次完成「挑片微調 + Exception-Only 例外把關（低信心字幕／未確定說話者／裁切警告／10 秒命名）」，並按 **「確認並送進 Premiere」**。**絕對不要未經使用者確認就自動交付出片。**
   - **後段全自動交付**：按下確認後全自動渲染 `-14 LUFS` MP4、分軌 SRT、`.otio`，並透過 Premiere Pro 2024 CEP Bridge 自動建序列與標記。
2. **保護 Antigravity 週額度**：
   - **絕對不要**直接用 `read_file` 逐段讀幾千行的 `transcript.txt`！
   - 前段繁重計算一律由本機 Python + RTX 3060 12GB（`python -m moonshot.cli analyze`）完成。
   - Antigravity 只讀濃縮後的 `WORK/topic_map_compact.md`（約 3–5 KB）與 `WORK/candidates_verified.json` 來協助審閱或回答剪輯師的調整指令。

## 標準執行流程

### 1. 檢查環境（首次）
```powershell
python -m moonshot.cli check
```

### 2. 前段 100% 全自動分析（停在單一閘門前）
```powershell
python -m moonshot.cli analyze --video "<直播檔路徑>" --workdir "<暫存工作資料夾>"
```
- 系統會自動偵測同目錄 `.live_chat.json`（若無且有給 `--url` 則自動下載）並自動對齊時間差。
- 所有大型暫存（16kHz WAV、480p 代理短片、截圖）都放在 `--workdir`（預設 `config.json` 的 `scratch_dir`）。

### 3. 彙整簡報並開啟唯一人工閘門
- 讀取 `WORK/topic_map_compact.md` 與 `WORK/candidates_verified.json`（不讀完整逐字稿），向使用者簡要回報：
  - 挑出幾支直式 Shorts、幾支橫式精華、有哪些系統標記的例外待確認。
- 啟動 Clip Review 2.0 讓使用者在瀏覽器一次完成把關並按下 **「確認並送進 Premiere」**：
```powershell
python -m moonshot.cli review --workdir "<WORK>"
```

### 4. 清理暫存（出片完成後選用）
```powershell
python -m moonshot.cli clean --workdir "<WORK>"
```
