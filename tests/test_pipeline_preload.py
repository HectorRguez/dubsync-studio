"""Stage overlap, background engine preloading, and the in-process WAV path that skips FLAC (models stubbed)."""

from __future__ import annotations

import subprocess
import threading
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

import libredub.common.ffmpeg as ffmpeg_mod
import libredub.gpu.worker as worker_mod
import libredub.stages as stages_mod
from libredub.common.ffmpeg import encode_wav_to_flac_bytes, transcode_director_proxy
from libredub.config import Settings
from libredub.gpu.client import GPUClient
from libredub.gpu.worker import LibreDubWorker
from libredub.stages import run_prepare_stage, run_voice_stage

WAIT_S = 30.0

SCRIPT_VTT = """WEBVTT

NOTE libredub: v1 | src=en | tgt=es | accent=Spain (Castilian Madrid)

NOTE speaker SPEAKER_00 | ref: 00:00.200-00:01.500 | voice: Warm male baritone | visual: Man on the left

NOTE source: You're a rock star.
style: Warm banter | energy: +0.0dB

1
00:00:00.200 --> 00:00:02.600
<v SPEAKER_00>¡Eres una estrella del rock and roll!</v>
"""


def _write_silent_wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(bytes(44100 * 4))
    return path


@pytest.fixture(autouse=True)
def _preload_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LIBREDUB_DISABLE_PRELOAD", raising=False)


@pytest.fixture
def fake_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the real proxy encode, which `test_editor_workflows.py` and the end-to-end tests cover."""

    def _proxy(_src: Path, out: Path, **_kw: Any) -> Path:
        out.write_bytes(b"proxy")
        return out

    monkeypatch.setattr(stages_mod, "transcode_director_proxy", _proxy)


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x223344:s=160x90:r=25:d=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="module")
def bg_flac(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    return encode_wav_to_flac_bytes(_write_silent_wav(tmp_path_factory.mktemp("bg") / "bg.wav"))


class _StubWorker:
    """In-process worker without `bg_wav_out_path`, so Stage 1 returns FLAC bytes."""

    def __init__(self, bg_flac: bytes) -> None:
        self.bg_flac = bg_flac
        self.preloads: list[str] = []

    def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str):
        return self.bg_flac, *self._stage1_results()

    @staticmethod
    def _stage1_results() -> tuple[dict[str, Any], dict[str, Any]]:
        stats = {"usd": 0.002, "vocals_rms_10hz_db": [-20.0] * 30, "vocal_env_25hz_db": [-18.0] * 75}
        shots = [{"shot_id": 0, "s0": 0, "s1": 40, "tracks": []}, {"shot_id": 1, "s0": 40, "s1": 75, "tracks": []}]
        return stats, {"total_frames": 75, "cut_indices": [0, 40], "shots": shots, "stats": {}}

    def preload_engine(self, target: str) -> bool:
        self.preloads.append(target)
        return True


class _LocalWavStubWorker(_StubWorker):
    """In-process worker that can write the background stem straight to disk."""

    writes_wav = True

    def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str, bg_wav_out_path: Path | None = None):
        assert bg_wav_out_path is not None
        if self.writes_wav:
            _write_silent_wav(bg_wav_out_path)
        return b"", *self._stage1_results()


def _client(worker: Any) -> GPUClient:
    return GPUClient(_worker=worker, backend_name="stub_gpu")


# ----------------------------------------------------------------------
# Director proxy: NVENC first, libx264 fallback
# ----------------------------------------------------------------------
def _record_ffmpeg(monkeypatch: pytest.MonkeyPatch, failing: tuple[str, ...]) -> list[list[str]]:
    calls: list[list[str]] = []

    def _run(args: list[str], ffmpeg_bin: str = "ffmpeg") -> None:
        calls.append(args)
        Path(args[-1]).write_bytes(b"x" * 2000)  # a failed encode leaves a partial file too
        if args[args.index("-c:v") + 1] in failing:
            raise RuntimeError("encoder failed")

    monkeypatch.setattr(ffmpeg_mod, "run_ffmpeg", _run)
    return calls


def _codecs(calls: list[list[str]]) -> list[str]:
    return [args[args.index("-c:v") + 1] for args in calls]


def test_proxy_uses_nvenc_when_it_works(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _record_ffmpeg(monkeypatch, failing=())
    proxy = transcode_director_proxy(tmp_path / "in.mp4", tmp_path / "proxy.mp4")
    assert _codecs(calls) == ["h264_nvenc"]
    cmd = " ".join(calls[0])
    assert "-preset p4 -rc vbr -cq 26 -pix_fmt yuv420p" in cmd and "-c:a aac -b:a 96k" in cmd and "min(640,iw)" in cmd
    assert [p.name for p in tmp_path.iterdir()] == [proxy.name]


def test_proxy_falls_back_to_libx264(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _record_ffmpeg(monkeypatch, failing=("h264_nvenc",))
    proxy = transcode_director_proxy(tmp_path / "in.mp4", tmp_path / "proxy.mp4")
    assert _codecs(calls) == ["h264_nvenc", "libx264"]
    assert "-crf 26 -preset fast -pix_fmt yuv420p" in " ".join(calls[1])
    assert [p.name for p in tmp_path.iterdir()] == [proxy.name]


def test_failed_proxy_raises_and_leaves_no_partial_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _record_ffmpeg(monkeypatch, failing=("h264_nvenc", "libx264"))
    with pytest.raises(RuntimeError, match="Proxy transcode failed.*encoder failed"):
        transcode_director_proxy(tmp_path / "in.mp4", tmp_path / "proxy.mp4")
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------
# Prepare stage
# ----------------------------------------------------------------------
def test_prepare_encodes_proxy_during_gpu_work_then_preloads_drama3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    proxy_started, gpu_started = threading.Event(), threading.Event()
    work_dir = tmp_path / "work"

    def _proxy(_src: Path, out: Path, **_kw: Any) -> Path:
        proxy_started.set()
        assert gpu_started.wait(WAIT_S), "gpu.prepare did not overlap the proxy"
        out.write_bytes(b"proxy")
        return out

    class _Worker(_StubWorker):
        def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str):
            gpu_started.set()
            assert proxy_started.wait(WAIT_S), "the proxy did not overlap gpu.prepare"
            return super().prepare_media_and_stems(_video, stage_job_id=stage_job_id)

        def preload_engine(self, target: str) -> bool:
            assert (work_dir / "prepare" / "state.json").exists()
            return super().preload_engine(target)

    monkeypatch.setattr(stages_mod, "transcode_director_proxy", _proxy)
    worker = _Worker(bg_flac)
    prep = run_prepare_stage(clip, work_dir, Settings(), gpu_client=_client(worker))
    assert Path(prep["proxy_mp4"]).read_bytes() == b"proxy"
    assert worker.preloads == ["drama3"]


def test_prepare_survives_a_failing_or_missing_preload(
    fake_proxy: None, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    class _Broken(_StubWorker):
        def preload_engine(self, target: str) -> bool:
            raise RuntimeError("no GPU")

    class _WithoutPreload(_StubWorker):
        preload_engine = None  # type: ignore[assignment]

    for cls in (_Broken, _WithoutPreload):
        gpu = _client(cls(bg_flac))
        assert run_prepare_stage(clip, tmp_path / cls.__name__, Settings(), gpu_client=gpu)["shots"] == 2


def test_stage_does_not_preload_a_worker_that_dies_with_the_process(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    worker = _StubWorker(bg_flac)
    monkeypatch.setattr(stages_mod, "create_gpu_client", lambda _settings: _client(worker))
    run_prepare_stage(clip, tmp_path / "work", Settings())
    assert worker.preloads == []


def test_prepare_uses_the_local_wav_without_flac(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    worker = _LocalWavStubWorker(bg_flac)
    work_dir = tmp_path / "work"

    def _no_decode(*_a: Any, **_k: Any) -> None:
        raise AssertionError("the background stem was decoded with FFmpeg")

    monkeypatch.setattr(stages_mod, "run_ffmpeg", _no_decode)
    run_prepare_stage(clip, work_dir, Settings(), gpu_client=_client(worker))
    with wave.open(str(work_dir / "bg_stem.wav")) as wf:
        assert wf.getnframes() == 44100
    assert [p.name for p in work_dir.glob("bg_stem*")] == ["bg_stem.wav"]

    # A stem left by an earlier run must not pass for a new one.
    worker.writes_wav = False
    with pytest.raises(RuntimeError, match="no background stem"):
        run_prepare_stage(clip, work_dir, Settings(), gpu_client=_client(worker))


def test_prepare_still_calls_a_patched_client_prepare(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    gpu = _client(_LocalWavStubWorker(bg_flac))
    calls: list[str] = []

    def _prepare(_video: bytes, *, stage_job_id: str, **_kw: Any):
        calls.append(stage_job_id)
        return gpu._worker.bg_flac, *gpu._worker._stage1_results()

    monkeypatch.setattr(gpu, "prepare", _prepare)
    run_prepare_stage(clip, tmp_path / "work", Settings(), gpu_client=gpu)
    assert len(calls) == 1 and (tmp_path / "work" / "bg_stem.wav").exists()


# ----------------------------------------------------------------------
# Voice stage
# ----------------------------------------------------------------------
def _run_voice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes, *, flagged: int
) -> tuple[_StubWorker, dict[str, Any]]:
    """Run prepare, then voice with a stubbed synthesis that reports `flagged` lines out of the timing band."""
    out = tmp_path / "out.wav"
    voice = SimpleNamespace(
        segment_placements={}, dubbed_audio_wav=out, dubbed_vocals_dry_wav=out, speaker_dry_tracks={},
        aligned_clips=[], gpu_cost_usd=0.0, feedback_stats={"flagged_count": flagged},
    )
    monkeypatch.setattr(stages_mod, "run_voice_synthesis", lambda *_a, **_k: voice)
    worker = _StubWorker(bg_flac)
    work_dir = tmp_path / "work"
    run_prepare_stage(clip, work_dir, Settings(), gpu_client=_client(worker))
    worker.preloads.clear()
    script = work_dir / "dub_script.vtt"
    script.write_text(SCRIPT_VTT, encoding="utf-8")
    return worker, run_voice_stage(clip, script, work_dir, Settings(), gpu_client=_client(worker))


def test_voice_preloads_tbdub_once_timing_is_clean(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    cuts: list[Any] = []
    real_turns = stages_mod.build_speaker_render_turns

    def _turns(*args: Any, **kwargs: Any) -> list[dict]:
        cuts.append(kwargs["cut_indices"])
        return real_turns(*args, **kwargs)

    monkeypatch.setattr(stages_mod, "build_speaker_render_turns", _turns)
    worker, res = _run_voice(monkeypatch, tmp_path, clip, bg_flac, flagged=0)
    assert res["flagged_timing_count"] == 0
    assert worker.preloads == ["tbdub"]
    assert cuts == [[0, 40]]


def test_voice_keeps_drama3_loaded_while_timing_needs_a_retry(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    worker, res = _run_voice(monkeypatch, tmp_path, clip, bg_flac, flagged=1)
    assert res["flagged_timing_count"] == 1
    assert worker.preloads == []


def test_disable_preload_env_suppresses_stage_preloads(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    monkeypatch.setenv("LIBREDUB_DISABLE_PRELOAD", "1")
    worker = _StubWorker(bg_flac)
    run_prepare_stage(clip, tmp_path / "prep_only", Settings(), gpu_client=_client(worker))
    assert worker.preloads == []
    worker, res = _run_voice(monkeypatch, tmp_path, clip, bg_flac, flagged=0)
    assert res["flagged_timing_count"] == 0 and worker.preloads == []


# ----------------------------------------------------------------------
# GPU worker
# ----------------------------------------------------------------------
@pytest.fixture
def gpu_worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[LibreDubWorker]:
    def _stems(_src: Path, _seps: Any, *, clean_vocals_16k_path: Path, bg_wav_out_path: Path | None = None, **_kw: Any):
        clean_vocals_16k_path.write_bytes(b"16k")
        if bg_wav_out_path is None:
            return b"fLaC", {"total_s": 1.0}
        bg_wav_out_path.write_bytes(b"RIFF")
        return b"", {"total_s": 1.0}

    def _tracks(_video: str, *_models: Any, fps: float, wait_clean_vocals_fn: Any) -> dict[str, Any]:
        assert wait_clean_vocals_fn().exists()
        return {"total_frames": 25, "shots": [], "stats": {}}

    monkeypatch.setattr(worker_mod, "normalize_video_to_25fps_bt709", lambda _src, _out: 0.1)
    monkeypatch.setattr(worker_mod, "ensure_stems_weights", lambda **_: None)
    monkeypatch.setattr(worker_mod, "ensure_vision_asd_weights", lambda: (None, None, None))
    monkeypatch.setattr(worker_mod, "_build_stems_separators", lambda: ())
    monkeypatch.setattr(worker_mod, "_run_stems_impl", _stems)
    monkeypatch.setattr(worker_mod, "_extract_tracks_and_asd_gpu", _tracks)
    monkeypatch.setattr(worker_mod, "_RetinaFaceGPU", lambda *a, **k: None)
    monkeypatch.setattr(worker_mod, "_LightASDScorer", lambda *a, **k: None)
    w = LibreDubWorker()
    yield w
    w.shutdown()


def test_worker_writes_local_bg_wav_instead_of_flac(gpu_worker: LibreDubWorker, tmp_path: Path) -> None:
    bg_wav = tmp_path / "bg.wav"
    bg, stats, _tracks = gpu_worker.prepare_media_and_stems(b"V", stage_job_id="local", bg_wav_out_path=bg_wav)
    assert bg == b"" and bg_wav.read_bytes() == b"RIFF" and stats["usd"] >= 0.0
    # Remote callers still get FLAC bytes.
    assert gpu_worker.prepare_media_and_stems(b"V", stage_job_id="remote")[0] == b"fLaC"


def test_worker_overlaps_normalization_with_both_weight_downloads(
    gpu_worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    all_running = threading.Barrier(3, timeout=WAIT_S)
    vision_done = threading.Event()

    def _vision() -> tuple[None, None, None]:
        all_running.wait()
        vision_done.set()
        return None, None, None

    def _build() -> tuple:
        # It ensures the vision weights itself, so the background download must be over by now.
        assert vision_done.is_set()
        return ()

    monkeypatch.setattr(worker_mod, "normalize_video_to_25fps_bt709", lambda _s, _o: (all_running.wait(), 0.1)[1])
    monkeypatch.setattr(worker_mod, "ensure_stems_weights", lambda **_: all_running.wait())
    monkeypatch.setattr(worker_mod, "ensure_vision_asd_weights", _vision)
    monkeypatch.setattr(worker_mod, "_build_stems_separators", _build)
    gpu_worker.prepare_media_and_stems(b"V", stage_job_id="j1")


def _join_preload(target: str) -> None:
    for t in threading.enumerate():
        if t.name == f"libredub-preload-{target}":
            t.join(WAIT_S)
            assert not t.is_alive()


def test_worker_preload_returns_while_the_gpu_is_busy(
    gpu_worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_mod, "_load_tbdub_pipeline", lambda **_k: ("pipeline", "prompt"))
    monkeypatch.setattr(worker_mod, "build_fast_dit_engine", lambda *_a, **_k: "fast_fn")
    with gpu_worker._gpu_lock:
        assert gpu_worker.preload_engine("tbdub") is True
        assert gpu_worker._tbdub_pipeline is None
    _join_preload("tbdub")
    assert gpu_worker._active_engine == "tbdub" and gpu_worker._tbdub_fast_fn == "fast_fn"


def test_worker_failed_preload_releases_the_half_loaded_engine(
    gpu_worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fail(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(worker_mod, "_load_tbdub_pipeline", lambda **_k: ("pipeline", "prompt"))
    monkeypatch.setattr(worker_mod, "build_fast_dit_engine", _fail)
    assert gpu_worker.preload_engine("tbdub") is True
    _join_preload("tbdub")
    assert gpu_worker._tbdub_pipeline is None and gpu_worker._active_engine == "idle"
    assert not gpu_worker._gpu_lock.locked()


def test_worker_preload_is_a_noop_when_disabled(gpu_worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIBREDUB_DISABLE_PRELOAD", "1")
    monkeypatch.setattr(
        worker_mod.threading, "Thread", lambda *a, **k: pytest.fail("a preload thread was started")
    )
    assert gpu_worker.preload_engine("drama3") is False
    assert gpu_worker.preload_engine("tbdub") is False
