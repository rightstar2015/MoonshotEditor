"""Single-Gate Clip Review 2.0 local HTTP server (127.0.0.1 only, stdlib, zero extra deps)."""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from moonshot.bridge.premiere_bridge import PremiereBridgeQueue
from moonshot.config import load_config, work_paths
from moonshot.ingest.chat import load_chat_jsonl
from moonshot.ingest.media import compute_waveform_peaks
from moonshot.intelligence.memory import record_review_feedback
from moonshot.render.ffmpeg_render import render_clip
from moonshot.render.otio_export import export_otio, export_premiere_xml_fallback
from moonshot.render.srt_writer import export_clip_srts
from moonshot.utils import load_json, save_json

WEB_DIR = Path(__file__).resolve().parent / "web"


class StudioContext:
    def __init__(self, workdir: Path, cfg: dict[str, Any]) -> None:
        self.paths = work_paths(workdir)
        self.cfg = cfg
        self.bridge = PremiereBridgeQueue()
        self.deliver_status: dict[str, Any] = {"running": False, "log": [], "done": False}
        self._lock = threading.Lock()

    def load_project_state(self) -> dict[str, Any]:
        meta = load_json(self.paths["meta"]) if self.paths["meta"].exists() else {}
        layout = load_json(self.paths["layout"]) if self.paths["layout"].exists() else {}
        transcript = load_json(self.paths["transcript"]) if self.paths["transcript"].exists() else {"segments": []}
        speakers = load_json(self.paths["speakers"]) if self.paths["speakers"].exists() else {"enabled": False, "clusters": {}}
        if self.paths["review_state"].exists():
            clips = load_json(self.paths["review_state"]).get("clips") or []
        elif self.paths["verified"].exists():
            clips = load_json(self.paths["verified"]).get("clips") or []
        elif self.paths["candidates"].exists():
            clips = load_json(self.paths["candidates"]).get("clips") or []
        else:
            clips = []

        # Build compact chat heatmap (1 bin per 30s)
        dur = float(meta.get("duration") or transcript.get("duration") or 1.0)
        n_bins = max(1, int(dur // 30) + 1)
        chat_heat = [0] * n_bins
        for m in load_chat_jsonl(self.paths["chat"]):
            idx = int(m["t"] // 30)
            if 0 <= idx < n_bins:
                chat_heat[idx] += 1

        waveform = []
        if self.paths["audio_16k"].exists():
            try:
                # 1 point per 10s for global overview
                peaks = compute_waveform_peaks(self.paths["audio_16k"], points_per_sec=1)
                step = max(1, len(peaks) // 360)
                waveform = peaks[::step][:360]
            except Exception:
                waveform = []

        return {
            "workdir": str(self.paths["dir"]),
            "meta": meta,
            "layout": layout,
            "speakers": speakers,
            "clips": clips,
            "chat_heat": chat_heat,
            "waveform": waveform,
            "bridge_connected": self.bridge.is_connected(),
            "deliver_status": self.deliver_status,
        }

    def run_deliver(self, clips: list[dict[str, Any]]) -> None:
        with self._lock:
            if self.deliver_status["running"]:
                return
            self.deliver_status = {"running": True, "log": ["開始後段全自動交付..."], "done": False, "error": None}

        def _worker() -> None:
            try:
                meta = load_json(self.paths["meta"])
                video_path = meta["source_video"]
                media_info = meta["media_info"]
                layout = load_json(self.paths["layout"]) if self.paths["layout"].exists() else {}
                transcript = load_json(self.paths["transcript"]) if self.paths["transcript"].exists() else {"segments": []}
                segs = transcript.get("segments") or []

                save_json({"source": video_path, "clips": clips}, self.paths["selections"])
                save_json({"clips": clips}, self.paths["review_state"])

                selected = [c for c in clips if c.get("selected", True)]
                manifest_clips: dict[str, Any] = {}
                for idx, clip in enumerate(selected, 1):
                    self.deliver_status["log"].append(f"[{idx}/{len(selected)}] 渲染與響度標準化：{clip['id']} {clip['title']}")
                    mp4 = render_clip(video_path, clip, layout, self.paths["clips"], self.cfg, media_info)
                    srt_info = export_clip_srts(clip, segs, self.paths["clips"], self.cfg)
                    manifest_clips[clip["id"]] = {"mp4": str(mp4), **srt_info}

                manifest = {"source": video_path, "clips": manifest_clips}
                save_json(manifest, self.paths["manifest"])

                self.deliver_status["log"].append("輸出 OpenTimelineIO (.otio) 與 Premiere 備援 XML...")
                export_otio(video_path, selected, manifest, media_info, self.paths["otio"])
                export_premiere_xml_fallback(video_path, selected, media_info, self.paths["premiere_xml"])

                # Record preference memory
                if self.paths["verified"].exists():
                    draft = load_json(self.paths["verified"]).get("clips") or []
                    record_review_feedback(draft, clips, Path(video_path).stem)

                # Enqueue Premiere Pro 2024 CEP Bridge delivery
                job = self.bridge.enqueue_deliver_package(video_path, selected, manifest, self.cfg)
                if self.bridge.is_connected():
                    self.deliver_status["log"].append(f"已送出 Premiere Pro 2024 Bridge 任務 ({job['job_id']})！")
                else:
                    self.deliver_status["log"].append(
                        "Premiere 面板尚未連線，任務已排隊；已同時輸出 timeline.otio 與 premiere_fallback.xml。"
                    )
                self.deliver_status["done"] = True
            except Exception as e:
                self.deliver_status["error"] = str(e)
                self.deliver_status["log"].append(f"錯誤：{e}")
            finally:
                self.deliver_status["running"] = False

        threading.Thread(target=_worker, daemon=True).start()


def make_handler(ctx: StudioContext):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # quiet console

        def _check_local(self) -> bool:
            host = (self.headers.get("Host") or "").split(":")[0]
            return host in ("127.0.0.1", "localhost")

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n).decode("utf-8") if n > 0 else "{}"
            return json.loads(body or "{}")

        def do_GET(self) -> None:
            if not self._check_local():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/api/project":
                self._send_json(ctx.load_project_state())
                return
            if parsed.path == "/api/deliver/status":
                self._send_json({
                    "bridge_connected": ctx.bridge.is_connected(),
                    "deliver_status": ctx.deliver_status,
                })
                return
            if parsed.path.startswith("/media/"):
                rel = unquote(parsed.path[len("/media/"):])
                target = (ctx.paths["dir"] / rel).resolve()
                if not str(target).startswith(str(ctx.paths["dir"].resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_local():
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            parsed = urlparse(self.path)
            body = self._read_json()

            if parsed.path == "/api/review/save":
                save_json({"clips": body.get("clips") or []}, ctx.paths["review_state"])
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/speakers/rename":
                mapping = body.get("map") or {}
                save_json(mapping, ctx.paths["speaker_map"])
                if ctx.paths["transcript"].exists():
                    tr = load_json(ctx.paths["transcript"])
                    for s in tr.get("segments") or []:
                        if s.get("speaker") in mapping:
                            s["speaker"] = mapping[s["speaker"]]
                    save_json(tr, ctx.paths["transcript"])
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/confirm_and_deliver":
                clips = body.get("clips") or []
                ctx.run_deliver(clips)
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/bridge/poll":
                ctx.bridge.heartbeat(body)
                job = ctx.bridge.pop_next()
                self._send_json({"job": job})
                return
            if parsed.path == "/api/bridge/ack":
                res = body.get("result") or {}
                ctx.bridge.ack(body.get("job_id", ""), bool(res.get("ok")), str(res.get("detail", "")))
                ctx.deliver_status["log"].append(f"Premiere 回報：{res.get('detail', '')}")
                self._send_json({"ok": True})
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def start_studio(workdir: Path | str, config_path: Path | str | None = None, open_browser: bool = True) -> None:
    cfg = load_config(config_path, hint_dir=workdir)
    scfg = cfg.get("studio", {})
    host = scfg.get("host", "127.0.0.1")
    port = int(scfg.get("port", 8765))
    ctx = StudioContext(Path(workdir), cfg)
    server = ThreadingHTTPServer((host, port), make_handler(ctx))
    url = f"http://{host}:{port}"
    print(f"Moonshot Studio (Clip Review 2.0) 啟動於 {url}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
