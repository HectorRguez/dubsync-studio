"""Local HTTP RPC server for the single-GPU RTX 5090 worker.

Security design:
  - JSON-only transport (zero `pickle`): thumbnail bytes inside `raw_tracks` are base64-encoded in JSON.
  - Binds `127.0.0.1` by default; refuses non-loopback binds (`0.0.0.0`) without `LIBREDUB_WORKER_TOKEN`.
  - No arbitrary local filesystem `video_path` inputs accepted over RPC.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from libredub.gpu.jobs import (
    JobError,
    JobStore,
    guess_content_type,
    parse_bool_flag,
    parse_multipart_form,
    validate_job_id,
)
from libredub.gpu.weights import ensure_all_weights
from libredub.gpu.wire import _b64d, _b64e, _to_json_safe
from libredub.gpu.worker import LibreDubWorker

_JOB_VOICE_RE = re.compile(r"^/v1/jobs/([^/]+)/voice$")
_JOB_RENDER_RE = re.compile(r"^/v1/jobs/([^/]+)/render$")
_JOB_FILES_RE = re.compile(r"^/v1/jobs/([^/]+)/files/(.+)$")
_JOB_ITEM_RE = re.compile(r"^/v1/jobs/([^/]+)$")

_SINGLETON_LOCK = threading.Lock()
_SINGLETON_WORKER: LibreDubWorker | None = None


def get_worker() -> LibreDubWorker:
    global _SINGLETON_WORKER
    if _SINGLETON_WORKER is not None:
        return _SINGLETON_WORKER
    with _SINGLETON_LOCK:
        if _SINGLETON_WORKER is None:
            w = LibreDubWorker()
            w.startup()
            _SINGLETON_WORKER = w
        return _SINGLETON_WORKER


def handle_rpc(action: str, payload: dict[str, Any], worker: LibreDubWorker | None = None) -> dict[str, Any]:
    """Dispatch a single JSON RPC action to the local RTX 5090 worker."""
    act = str(action or "").strip().lower()
    if act == "health":
        return {"ok": True, "status": "ready"}
    if act == "ensure_weights":
        return {"ok": True, "result": ensure_all_weights()}

    if "stage_job_id" in payload:
        payload = {**payload, "stage_job_id": validate_job_id(payload["stage_job_id"])}

    w = worker or get_worker()

    if act == "prepare":
        video_bytes = _b64d(payload.get("video_b64"))
        if not video_bytes:
            raise ValueError("prepare requires `video_b64`")
        kwargs: dict[str, Any] = {"stage_job_id": str(payload["stage_job_id"])}
        if payload.get("transcribe"):
            kwargs["transcribe"] = True
            kwargs["source_lang"] = str(payload.get("source_lang") or "")
        bg_flac, stems_stats, raw_tracks = w.prepare_media_and_stems(video_bytes, **kwargs)
        return {
            "ok": True,
            "bg_flac_b64": _b64e(bg_flac),
            "stems_stats": _to_json_safe(stems_stats),
            "raw_tracks": _to_json_safe(raw_tracks),
        }

    if act == "convert_voices":
        raw_clips = payload.get("clips_by_speaker") or {}
        clips_by_spk: dict[str, list[tuple[str, bytes]]] = {
            str(spk): [(str(k), _b64d(b64)) for k, b64 in pairs]
            for spk, pairs in raw_clips.items()
        }
        fb_bytes = _b64d(payload.get("fallback_video_b64"))
        converted, stats = w.convert_voices_batch(
            payload.get("speaker_ref_windows") or {},
            clips_by_spk,
            stage_job_id=str(payload["stage_job_id"]),
            fallback_video_bytes=fb_bytes,
            tau=float(payload.get("tau", 0.3)),
        )
        return {
            "ok": True,
            "converted_b64": {k: _b64e(v) for k, v in converted.items()},
            "stats": _to_json_safe(stats),
        }

    if act == "synthesize_drama3":
        refs_in: dict[str, dict[str, Any]] = {}
        for spk, info in (payload.get("refs") or {}).items():
            refs_in[str(spk)] = {
                "wav_bytes": _b64d(info.get("wav_b64")),
                "text": str(info.get("text") or ""),
            }
        wavs_out, stats = w.synthesize_drama3_batch(refs_in, payload.get("jobs") or [])
        return {
            "ok": True,
            "wavs_b64": {k: _b64e(v) for k, v in wavs_out.items()},
            "stats": _to_json_safe(stats),
        }

    if act == "render":
        video_bytes = _b64d(payload.get("video_b64"))
        audio_map = {str(k): _b64d(v) for k, v in (payload.get("audio_bytes_map_b64") or {}).items()}
        mp4_bytes, stats = w.run_lipsync_slice(
            video_bytes,
            payload.get("render_jobs") or [],
            audio_map,
            stage_job_id=str(payload["stage_job_id"]),
            export_alpha_overlays=bool(payload.get("export_alpha_overlays", False)),
            source_fps_str=str(payload.get("source_fps_str") or ""),
        )
        return {
            "ok": True,
            "mp4_b64": _b64e(mp4_bytes),
            "stats": _to_json_safe(stats),
        }

    if act == "reset_timeline":
        w.reset_timeline()
        return {"ok": True}

    if act == "get_timeline":
        return {"ok": True, "events": _to_json_safe(w.get_timeline())}

    if act == "preload":
        return {"ok": True, "scheduled": w.preload_engine(str(payload.get("target") or ""))}

    if act == "cleanup":
        return {"ok": True, "removed": w.cleanup_job(str(payload.get("stage_job_id") or ""))}

    raise ValueError(f"Unknown RPC action: {action!r}")


def create_http_server(
    host: str,
    port: int,
    *,
    worker: Any,
    token: str = "",
    job_store: JobStore | None = None,
) -> ThreadingHTTPServer:
    """Create the LibreDub HTTP server (`GET /health`, `/v1/jobs/*`, and legacy `POST /rpc`)."""
    store = job_store or JobStore()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if token and self.headers.get("Authorization", "") != f"Bearer {token}":
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return False
            return True

        def _content_length(self) -> int:
            raw = self.headers.get("Content-Length")
            if raw is None or not str(raw).strip():
                return 0
            try:
                n = int(raw)
            except ValueError as exc:
                raise JobError(400, f"Invalid Content-Length: {raw!r}") from exc
            if n < 0:
                raise JobError(400, f"Negative Content-Length: {n}")
            return n

        def _read_body_bytes(self) -> bytes:
            length = self._content_length()
            if length <= 0:
                return b""
            return self.rfile.read(length)

        def _stream_body_to_file(self, dst_path: Path) -> int:
            length = self._content_length()
            if length <= 0:
                raise JobError(400, "Empty upload body")
            remaining = length
            written = 0
            with dst_path.open("wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
            return written

        def _parse_url(self) -> tuple[str, dict[str, str]]:
            parsed = urllib.parse.urlsplit(self.path)
            qs = {k: v[-1] for k, v in urllib.parse.parse_qs(parsed.query, keep_blank_values=True).items() if v}
            return parsed.path, qs

        def do_GET(self) -> None:
            path, _qs = self._parse_url()
            clean = path.rstrip("/")
            if clean == "/health":
                self._send_json(200, {"ok": True, "status": "ready"})
                return
            m_file = _JOB_FILES_RE.match(path)
            if m_file:
                if not self._check_auth():
                    return
                try:
                    job_id = urllib.parse.unquote(m_file.group(1))
                    relpath = urllib.parse.unquote(m_file.group(2))
                    artifact = store.resolve_artifact(job_id, relpath)
                    size = artifact.stat().st_size
                    self.send_response(200)
                    self.send_header("Content-Type", guess_content_type(artifact))
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with artifact.open("rb") as fh:
                        while True:
                            chunk = fh.read(1024 * 1024)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                except JobError as exc:
                    self._send_json(exc.status, {"ok": False, "error": exc.message})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return
            self._send_json(404, {"ok": False, "error": "not found"})

        def do_DELETE(self) -> None:
            path, _qs = self._parse_url()
            m_del = _JOB_ITEM_RE.match(path.rstrip("/"))
            if not m_del:
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            if not self._check_auth():
                return
            try:
                job_id = urllib.parse.unquote(m_del.group(1))
                self._send_json(200, store.delete_job(job_id))
            except JobError as exc:
                self._send_json(exc.status, {"ok": False, "error": exc.message})
            except json.JSONDecodeError as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            # Without a token, any web page open in the user's browser could POST here.
            if not token and self.headers.get("Sec-Fetch-Site") == "cross-site":
                self._send_json(403, {"ok": False, "error": "cross-site browser requests need LIBREDUB_WORKER_TOKEN"})
                return
            path, qs = self._parse_url()
            clean = path.rstrip("/")
            ctype = self.headers.get("Content-Type", "")
            try:
                if clean == "/v1/jobs/prepare":
                    src_lang = qs.get("src", "")
                    with_whisper = parse_bool_flag(qs.get("with_whisper"), False)
                    filename = qs.get("filename") or self.headers.get("X-Filename") or "input.mp4"
                    if "multipart/form-data" in ctype.lower():
                        fields, files = parse_multipart_form(ctype, self._read_body_bytes())
                        if not files:
                            raise JobError(400, "Missing uploaded video file in multipart form (use -F file=@video.mp4)")
                        up_name, up_bytes = files.get("file") or files.get("video") or next(iter(files.values()))
                        src_lang = fields.get("src", src_lang)
                        with_whisper = parse_bool_flag(fields.get("with_whisper"), with_whisper)
                        job_id, jdir, src_path, work_dir = store.allocate_job(up_name or filename)
                        src_path.write_bytes(up_bytes)
                    else:
                        job_id, jdir, src_path, work_dir = store.allocate_job(filename)
                        try:
                            self._stream_body_to_file(src_path)
                        except Exception:
                            store.delete_job(job_id)
                            raise
                    out = store.run_prepare(
                        worker,
                        job_id=job_id,
                        job_dir=jdir,
                        source_video=src_path,
                        work_dir=work_dir,
                        source_lang=src_lang,
                        with_whisper=with_whisper,
                    )
                    self._send_json(200, out)
                    return

                m_voice = _JOB_VOICE_RE.match(clean)
                if m_voice:
                    job_id = urllib.parse.unquote(m_voice.group(1))
                    raw = self._read_body_bytes()
                    if "multipart/form-data" in ctype.lower():
                        fields, files = parse_multipart_form(ctype, raw)
                        if files:
                            _, script_bytes = files.get("script") or files.get("file") or next(iter(files.values()))
                        elif "script_vtt" in fields or "script" in fields:
                            script_bytes = (fields.get("script_vtt") or fields.get("script") or "").encode("utf-8")
                        else:
                            raise JobError(400, "Missing dub_script.vtt in multipart form (use -F script=@dub_script.vtt)")
                    elif "application/json" in ctype.lower():
                        body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
                        script_bytes = str(body.get("script_vtt") or body.get("script") or "").encode("utf-8")
                    else:
                        script_bytes = raw
                    out = store.run_voice(worker, job_id=job_id, script_vtt_bytes=script_bytes)
                    self._send_json(200, out)
                    return

                m_render = _JOB_RENDER_RE.match(clean)
                if m_render:
                    job_id = urllib.parse.unquote(m_render.group(1))
                    nle_bundle = parse_bool_flag(qs.get("nle_bundle"), False)
                    burn_subtitles = parse_bool_flag(qs.get("burn_subtitles"), False)
                    no_subtitles = parse_bool_flag(qs.get("no_subtitles"), False)
                    face_overrides_obj: dict[str, Any] | list[Any] | None = None
                    raw = self._read_body_bytes()
                    if raw.strip():
                        if "multipart/form-data" in ctype.lower():
                            fields, files = parse_multipart_form(ctype, raw)
                            nle_bundle = parse_bool_flag(fields.get("nle_bundle"), nle_bundle)
                            burn_subtitles = parse_bool_flag(fields.get("burn_subtitles"), burn_subtitles)
                            no_subtitles = parse_bool_flag(fields.get("no_subtitles"), no_subtitles)
                            if files:
                                _, ov_bytes = files.get("face_overrides") or files.get("file") or next(iter(files.values()))
                                face_overrides_obj = json.loads(ov_bytes.decode("utf-8"))
                            elif fields.get("face_overrides"):
                                face_overrides_obj = json.loads(fields["face_overrides"])
                        else:
                            body = json.loads(raw.decode("utf-8"))
                            if isinstance(body, dict) and (
                                "nle_bundle" in body
                                or "burn_subtitles" in body
                                or "no_subtitles" in body
                                or "face_overrides" in body
                            ):
                                nle_bundle = parse_bool_flag(body.get("nle_bundle"), nle_bundle)
                                burn_subtitles = parse_bool_flag(body.get("burn_subtitles"), burn_subtitles)
                                no_subtitles = parse_bool_flag(body.get("no_subtitles"), no_subtitles)
                                if body.get("face_overrides") is not None:
                                    face_overrides_obj = body["face_overrides"]
                            else:
                                face_overrides_obj = body
                    out = store.run_render(
                        worker,
                        job_id=job_id,
                        face_overrides_obj=face_overrides_obj,
                        nle_bundle=nle_bundle,
                        enable_subtitles=not no_subtitles,
                        burn_subtitles=burn_subtitles,
                    )
                    self._send_json(200, out)
                    return

                if clean == "/rpc":
                    body = json.loads(self._read_body_bytes().decode("utf-8"))
                    out = handle_rpc(str(body.get("action") or ""), dict(body.get("payload") or {}), worker=worker)
                    self._send_json(200, out)
                    return

                self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
            except JobError as exc:
                self._send_json(exc.status, {"ok": False, "error": exc.message})
            except json.JSONDecodeError as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return ThreadingHTTPServer((host, port), _Handler)


def serve_http(host: str | None = None, port: int = 8080, *, allow_insecure_no_auth: bool = False) -> None:
    """Serve the LibreDub GPU worker over HTTP (`GET /health`, `/v1/jobs/*`, `POST /rpc`)."""
    token = (os.environ.get("LIBREDUB_WORKER_TOKEN") or os.environ.get("DUBSYNC_WORKER_TOKEN") or "").strip()
    bind_host = host or ("0.0.0.0" if token else "127.0.0.1")
    if bind_host not in ("127.0.0.1", "localhost", "::1") and not token and not allow_insecure_no_auth:
        raise RuntimeError(
            "Refusing to bind non-loopback address without LIBREDUB_WORKER_TOKEN. "
            "Set LIBREDUB_WORKER_TOKEN or bind 127.0.0.1."
        )
    worker = get_worker()
    httpd = create_http_server(bind_host, port, worker=worker, token=token)
    print(
        f"[LibreDubWorker] HTTP server listening on http://{bind_host}:{port} "
        f"(/v1/jobs/*, /rpc; auth={'token' if token else 'loopback'})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.shutdown()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LibreDub local RTX 5090 GPU worker server")
    parser.add_argument(
        "--host",
        default=os.environ.get("LIBREDUB_WORKER_HOST") or os.environ.get("DUBSYNC_WORKER_HOST") or "",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LIBREDUB_WORKER_PORT") or os.environ.get("DUBSYNC_WORKER_PORT") or "8080"),
    )
    parser.add_argument("--allow-insecure-no-auth", action="store_true")
    parser.add_argument("--ensure-weights", action="store_true", help="Download all ungated weights and exit.")
    args = parser.parse_args(argv)

    if args.ensure_weights:
        print(json.dumps(ensure_all_weights(), indent=2), flush=True)
        return

    serve_http(host=args.host or None, port=args.port, allow_insecure_no_auth=args.allow_insecure_no_auth)


if __name__ == "__main__":
    main()
