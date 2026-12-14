"""MoonshotEditor CLI entrypoint."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from moonshot.config import load_config, work_paths
from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.pipeline import run_post_auto, run_pre_auto
from moonshot.studio.server import start_studio
from moonshot.utils import parse_ts


def cmd_check(_args: argparse.Namespace) -> int:
    ok = True
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        print(f"{'✅' if found else '❌'} {tool}: {found or '未安裝'}")
        if not found:
            ok = False
    for mod, label in (
        ("torch", "PyTorch (GPU 加速)"),
        ("faster_whisper", "faster-whisper (ASR 備援)"),
        ("funasr", "FunASR / SenseVoice (選用高速中文 ASR)"),
        ("opencc", "OpenCC (繁簡轉換)"),
        ("jieba", "jieba (自然斷句)"),
        ("PIL", "Pillow (Auto-Layout)"),
    ):
        try:
            __import__(mod)
            print(f"✅ {label}")
        except ImportError:
            print(f"ℹ️ {label}: 未安裝（選用或可補裝）")
    cfg = load_config()
    prov = IntelligenceProvider(cfg)
    print(f"🤖 目前自動偵測的 Intelligence 引擎：{prov.active_backend}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="moonshot", description="MoonshotEditor: Single-Gate Multimodal Stream Highlights")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="檢查本機環境與模型狀態")
    p_chk.set_defaults(func=cmd_check)

    p_an = sub.add_parser("analyze", help="執行前段 100% 全自動分析直到單一人工閘門")
    p_an.add_argument("--video", required=True, help="直播影片路徑")
    p_an.add_argument("--workdir", help="工作暫存資料夾（預設使用 config.scratch_dir）")
    p_an.add_argument("--config", help="設定檔路徑")
    p_an.add_argument("--chat-file", help="指定聊天室 live_chat.json（預設自動偵測）")
    p_an.add_argument("--url", help="YouTube 網址（找不到本機聊天室時自動抓取）")
    p_an.add_argument("--start", help="只分析起始時間（測試用）")
    p_an.add_argument("--end", help="只分析結束時間（測試用）")
    p_an.add_argument("--force", action="store_true", help="忽略快取全部重跑")
    p_an.add_argument("--open-review", action="store_true", help="分析完直接開啟 Clip Review 2.0")

    p_rev = sub.add_parser("review", help="開啟唯一人工閘門 Clip Review 2.0")
    p_rev.add_argument("--workdir", required=True, help="工作資料夾")
    p_rev.add_argument("--config", help="設定檔路徑")
    p_rev.add_argument("--no-browser", action="store_true")

    p_del = sub.add_parser("deliver", help="無介面直接執行後段全自動渲染與 OTIO/XML 匯出")
    p_del.add_argument("--workdir", required=True)
    p_del.add_argument("--config")

    p_cln = sub.add_parser("clean", help="清除大型中繼暫存檔（wav / proxies）")
    p_cln.add_argument("--workdir", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "check":
        return cmd_check(args)
    if args.cmd == "analyze":
        st = parse_ts(args.start) if args.start else None
        en = parse_ts(args.end) if args.end else None
        res = run_pre_auto(
            args.video,
            workdir=args.workdir,
            config_path=args.config,
            chat_file=args.chat_file,
            url=args.url,
            start=st,
            end=en,
            force=args.force,
        )
        print(f"\n✅ 前段全自動完成！工作目錄：{res['workdir']}（{res['clips_count']} 支候選，{res['exceptions_count']} 項待確認例外）")
        if args.open_review:
            start_studio(res["workdir"], config_path=args.config)
        return 0
    if args.cmd == "review":
        start_studio(args.workdir, config_path=args.config, open_browser=not args.no_browser)
        return 0
    if args.cmd == "deliver":
        res = run_post_auto(args.workdir, config_path=args.config)
        print(f"✅ 後段交付完成：已渲染 {res['rendered']} 支片段 → {res['otio']}")
        return 0
    if args.cmd == "clean":
        paths = work_paths(args.workdir)
        for p in (paths["audio_16k"], paths["vocals_16k"]):
            if p.exists():
                p.unlink()
        if paths["proxies"].exists():
            shutil.rmtree(paths["proxies"], ignore_errors=True)
        print(f"🧹 已清理暫存：{paths['dir']}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
