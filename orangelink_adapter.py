"""OrangeLink protocol 1 adapter for MoonshotEditor V2."""

from __future__ import annotations

import sys
from pathlib import Path

from moonshot.cli import cmd_check
from moonshot.config import load_config, work_paths
from moonshot.pipeline import run_pre_auto
from moonshot.studio.server import start_studio
from moonshot.utils import load_json, save_json


def _run_find(req_path: Path, res_path: Path) -> int:
    req = load_json(req_path)
    item = req.get("item") or {}
    opts = req.get("options") or {}
    video = item.get("original") or item.get("path")
    chat_file = item.get("chat_file")
    workdir = req.get("workdir")
    if not video:
        print("request.json 缺少影片路徑", file=sys.stderr)
        return 1

    res = run_pre_auto(
        video,
        workdir=workdir,
        chat_file=chat_file,
        force=bool(opts.get("force", False)),
    )
    paths = work_paths(res["workdir"])
    verified = load_json(paths["verified"]) if paths["verified"].exists() else {"clips": []}
    layout = load_json(paths["layout"]) if paths["layout"].exists() else {}
    presets = layout.get("presets") or {}

    out_clips = []
    for c in verified.get("clips") or []:
        segs = c.get("segments") or []
        if not segs:
            continue
        crop_key = segs[0].get("crop")
        crop_box = presets.get(crop_key) if isinstance(crop_key, str) else crop_key
        out_clips.append({
            "in": float(segs[0]["in"]),
            "out": float(segs[-1]["out"]),
            "name": c.get("title") or c["id"],
            "format": c.get("format", "horizontal"),
            "confidence": c.get("confidence", "中"),
            "summary": c.get("summary", ""),
            "crop": crop_box,
            "notes": c.get("notes") or [],
        })

    save_json({"protocol": 1, "clips": out_clips}, res_path)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args or args[0] == "check":
        return cmd_check(None)  # type: ignore[arg-type]
    if args[0] == "find" and len(args) >= 3:
        return _run_find(Path(args[1]), Path(args[2]))
    if args[0] == "ui":
        cfg = load_config()
        scratch = Path(cfg.get("scratch_dir") or ".")
        # Pick most recently modified workdir inside scratch_dir
        dirs = sorted([d for d in scratch.iterdir() if d.is_dir() and (d / "project_meta.json").exists()],
                      key=lambda p: p.stat().st_mtime, reverse=True) if scratch.exists() else []
        if not dirs:
            print("尚未有已分析的專案，請先對影片執行分析。")
            return 1
        start_studio(dirs[0])
        return 0
    print("Usage: orangelink_adapter.py [check | find <req> <res> | ui]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
