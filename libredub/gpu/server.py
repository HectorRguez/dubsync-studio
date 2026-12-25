"""LibreDub GPU worker HTTP server (`/v1/jobs/*` and the CLI's `/rpc`).

Security design:
  - JSON-only transport (zero `pickle`): thumbnail bytes inside `raw_tracks` are base64-encoded in JSON.
  - Binds `127.0.0.1` without `LIBREDUB_WORKER_TOKEN`, `0.0.0.0` with it. `--host` sets another address, but a
    non-loopback one without a token is refused unless `--allow-insecure-no-auth` is given.
  - No arbitrary local filesystem `video_path` inputs accepted over RPC.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from libredub.config import _load_dotenv
from libredub.gpu.client import shut_down_on_signals
from libredub.gpu.jobs import (
    JobError,
    JobStore,
    guess_content_type,
    parse_bool_flag,
    parse_multipart_form,
    sanitize_filename,
    validate_job_id,
)
from libredub.gpu.weights import ensure_all_weights
from libredub.gpu.wire import _b64d, _b64e, _to_json_safe
from libredub.gpu.worker import LibreDubWorker

_JOB_VOICE_RE = re.compile(r"^/v1/jobs/([^/]+)/voice$")
_JOB_RENDER_RE = re.compile(r"^/v1/jobs/([^/]+)/render$")
_JOB_FILES_RE = re.compile(r"^/v1/jobs/([^/]+)/files/(.+)$")
_JOB_ITEM_RE = re.compile(r"^/v1/jobs/([^/]+)$")


def handle_rpc(action: str, payload: dict[str, Any], worker: LibreDubWorker) -> dict[str, Any]:
    """Dispatch a single JSON RPC action to the GPU worker."""
    act = str(action or "").strip().lower()
    if "stage_job_id" in payload:
        payload = {**payload, "stage_job_id": validate_job_id(payload["stage_job_id"])}

    if act == "prepare":
        video_bytes = _b64d(payload.get("video_b64"))
        if not video_bytes:
            raise ValueError("prepare requires `video_b64`")
        kwargs: dict[str, Any] = {"stage_job_id": str(payload["stage_job_id"])}
        if payload.get("transcribe"):
            kwargs["transcribe"] = True
            kwargs["source_lang"] = str(payload.get("source_lang") or "")
        bg_flac, stems_stats, raw_tracks = worker.prepare_media_and_stems(video_bytes, **kwargs)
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
        converted, stats = worker.convert_voices_batch(
            payload.get("speaker_ref_windows") or {},
            clips_by_spk,
            stage_job_id=str(payload["stage_job_id"]),
            fallback_video_bytes=fb_bytes,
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
        wavs_out, stats = worker.synthesize_drama3_batch(refs_in, payload.get("jobs") or [])
        return {
            "ok": True,
            "wavs_b64": {k: _b64e(v) for k, v in wavs_out.items()},
            "stats": _to_json_safe(stats),
        }

    if act == "render":
        video_bytes = _b64d(payload.get("video_b64"))
        audio_map = {str(k): _b64d(v) for k, v in (payload.get("audio_bytes_map_b64") or {}).items()}
        mp4_bytes, stats = worker.run_lipsync_slice(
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

    if act == "preload":
        return {"ok": True, "scheduled": worker.preload_engine(str(payload.get("target") or ""))}

    if act == "cleanup":
        return {"ok": True, "removed": worker.cleanup_job(str(payload.get("stage_job_id") or ""))}

    raise ValueError(f"Unknown RPC action: {action!r}")


def create_http_server(
    host: str,
    port: int,
    *,
    worker: Any,
    token: str = "",
    job_store: JobStore | None = None,
) -> ThreadingHTTPServer:
    """Create the LibreDub HTTP server (`GET /health`, `/v1/jobs/*`, and `POST /rpc`)."""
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

        def _send_exception(self, exc: Exception) -> None:
            if isinstance(exc, JobError):
                self._send_json(exc.status, {"ok": False, "error": exc.message})
            elif isinstance(exc, json.JSONDecodeError):
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            else:
                traceback.print_exception(exc)
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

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

        def _iter_body(self) -> Iterator[bytes]:
            length = remaining = self._content_length()
            while remaining > 0:
                chunk = self.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise JobError(400, f"Incomplete upload: received {length - remaining} of {length} bytes")
                remaining -= len(chunk)
                yield chunk

        def _read_body_bytes(self) -> bytes:
            return b"".join(self._iter_body())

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
                    fh = artifact.open("rb")
                except Exception as exc:
                    self._send_exception(exc)
                    return
                with fh:
                    self.send_response(200)
                    self.send_header("Content-Type", guess_content_type(artifact))
                    self.send_header("Content-Length", str(os.fstat(fh.fileno()).st_size))
                    self.end_headers()
                    shutil.copyfileobj(fh, self.wfile, 1024 * 1024)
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
                with store.exclusive(job_id):
                    out = store.delete_job(worker, job_id)
            except Exception as exc:
                self._send_exception(exc)
                return
            self._send_json(200, out)

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            # Without a token, any web page open in the user's browser could POST here. Browsers send
            # Sec-Fetch-Site only to https and localhost addresses; elsewhere Origin has to match Host.
            origin = self.headers.get("Origin")
            cross_origin = origin and origin.partition("://")[2] != self.headers.get("Host")
            site = self.headers.get("Sec-Fetch-Site", "cross-site" if cross_origin else "same-origin")
            if not token and site in ("cross-site", "same-site"):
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
                    job_id, jdir, src_path, work_dir = store.allocate_job(filename)
                    try:
                        if "multipart/form-data" in ctype.lower():
                            with tempfile.TemporaryDirectory(dir=jdir) as tmp:
                                fields, files = parse_multipart_form(ctype, self._iter_body(), Path(tmp))
                                if not files:
                                    raise JobError(
                                        400, "Missing uploaded video file in multipart form (use -F file=@video.mp4)"
                                    )
                                up_name, up_path = files.get("file") or files.get("video") or next(iter(files.values()))
                                src_path = up_path.rename(src_path.with_name(sanitize_filename(up_name or filename)))
                            src_lang = fields.get("src", src_lang)
                            with_whisper = parse_bool_flag(fields.get("with_whisper"), with_whisper)
                        else:
                            with src_path.open("wb") as fh:
                                fh.writelines(self._iter_body())
                        out = store.run_prepare(
                            worker,
                            job_id=job_id,
                            job_dir=jdir,
                            source_video=src_path,
                            work_dir=work_dir,
                            source_lang=src_lang,
                            with_whisper=with_whisper,
                        )
                    except Exception:
                        # The error reply carries no job_id, so the client could never delete this job.
                        store.delete_job(worker, job_id)
                        raise

                elif m_voice := _JOB_VOICE_RE.match(clean):
                    job_id = urllib.parse.unquote(m_voice.group(1))
                    if "multipart/form-data" in ctype.lower():
                        with tempfile.TemporaryDirectory() as tmp:
                            _, files = parse_multipart_form(ctype, self._iter_body(), Path(tmp))
                            if not files:
                                raise JobError(400, "Missing dub_script.vtt in multipart form (use -F script=@dub_script.vtt)")
                            _, script_path = files.get("script") or files.get("file") or next(iter(files.values()))
                            script_bytes = script_path.read_bytes()
                    else:
                        script_bytes = self._read_body_bytes()
                    with store.exclusive(job_id):
                        out = store.run_voice(worker, job_id=job_id, script_vtt_bytes=script_bytes)

                elif m_render := _JOB_RENDER_RE.match(clean):
                    job_id = urllib.parse.unquote(m_render.group(1))
                    nle_bundle = parse_bool_flag(qs.get("nle_bundle"), False)
                    burn_subtitles = parse_bool_flag(qs.get("burn_subtitles"), False)
                    no_subtitles = parse_bool_flag(qs.get("no_subtitles"), False)
                    face_overrides_obj: dict[str, Any] | list[Any] | None = None
                    raw = self._read_body_bytes()
                    if raw.strip():
                        body = json.loads(raw.decode("utf-8"))
                        # An empty object holds no options: it clears the stored overrides, as an empty list does.
                        if isinstance(body, dict) and body:
                            nle_bundle = parse_bool_flag(body.pop("nle_bundle", None), nle_bundle)
                            burn_subtitles = parse_bool_flag(body.pop("burn_subtitles", None), burn_subtitles)
                            no_subtitles = parse_bool_flag(body.pop("no_subtitles", None), no_subtitles)
                            face_overrides_obj = body.pop("face_overrides", None)
                            if "assignments" in body:
                                face_overrides_obj = body
                            elif body:
                                raise JobError(400, f"Unknown keys in the render body: {', '.join(body)}")
                        else:
                            face_overrides_obj = body
                    with store.exclusive(job_id):
                        out = store.run_render(
                            worker,
                            job_id=job_id,
                            face_overrides_obj=face_overrides_obj,
                            nle_bundle=nle_bundle,
                            enable_subtitles=not no_subtitles,
                            burn_subtitles=burn_subtitles,
                        )

                elif clean == "/rpc":
                    body = json.loads(self._read_body_bytes().decode("utf-8"))
                    out = handle_rpc(str(body.get("action") or ""), dict(body.get("payload") or {}), worker=worker)

                else:
                    raise JobError(404, f"Unknown endpoint: {path}")
            except Exception as exc:
                self._send_exception(exc)
                return
            self._send_json(200, out)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_http(host: str | None = None, port: int = 8080, *, allow_insecure_no_auth: bool = False) -> None:
    """Serve the LibreDub GPU worker over HTTP (`GET /health`, `/v1/jobs/*`, `POST /rpc`)."""
    token = (os.environ.get("LIBREDUB_WORKER_TOKEN") or os.environ.get("DUBSYNC_WORKER_TOKEN") or "").strip()
    bind_host = host or ("0.0.0.0" if token else "127.0.0.1")
    if token:
        auth = "token"
    elif bind_host in ("127.0.0.1", "localhost", "::1"):
        auth = "loopback-only"
    elif allow_insecure_no_auth:
        auth = "NONE, anyone who can reach this port can use the worker; set LIBREDUB_WORKER_TOKEN to prevent that"
    else:
        raise RuntimeError(
            "Refusing to bind non-loopback address without LIBREDUB_WORKER_TOKEN. "
            "Set LIBREDUB_WORKER_TOKEN or bind 127.0.0.1."
        )
    worker = LibreDubWorker()
    shut_down_on_signals(worker)
    worker.startup()
    httpd = create_http_server(bind_host, port, worker=worker, token=token)
    print(
        f"[LibreDubWorker] HTTP server listening on http://{bind_host}:{port} "
        f"(/v1/jobs/*, /rpc; auth={auth})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.shutdown()


def main(argv: list[str] | None = None) -> None:
    _load_dotenv(Path.cwd() / ".env")
    parser = argparse.ArgumentParser(description="LibreDub GPU worker HTTP server")
    parser.add_argument(
        "--host",
        default=os.environ.get("LIBREDUB_WORKER_HOST", ""),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("LIBREDUB_WORKER_PORT") or "8080"),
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
