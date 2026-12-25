"""Stage overlap, background engine preloading, and the in-process WAV path that skips FLAC (models stubbed)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import wave
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

import libredub.common.ffmpeg as ffmpeg_mod
import libredub.gpu.worker as worker_mod
import libredub.stages as stages_mod
from libredub.cli import main as cli_main
from libredub.common.ffmpeg import encode_wav_to_flac_bytes, transcode_director_proxy
from libredub.config import Settings
from libredub.gpu.client import GPUClient
from libredub.gpu.profile import build_gpu_profile
from libredub.gpu.worker import LibreDubWorker
from libredub.stages import run_prepare_stage, run_render_stage, run_voice_stage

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
    """Worker that ignores `bg_wav_out_path` and returns FLAC bytes, as a remote one does."""

    def __init__(self, bg_flac: bytes) -> None:
        self.bg_flac = bg_flac
        self.preloads: list[str] = []

    def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str, bg_wav_out_path: Path | None = None, **_kw: Any):
        return self.bg_flac, *self._stage1_results()

    @staticmethod
    def _stage1_results() -> tuple[dict[str, Any], dict[str, Any]]:
        stats = {"usd": 0.002, "vocals_rms_10hz_db": [-20.0] * 20 + [-80.0] * 10, "vocal_env_25hz_db": [-18.0] * 75}
        shots = [{"shot_id": 0, "s0": 0, "s1": 40, "tracks": []}, {"shot_id": 1, "s0": 40, "s1": 75, "tracks": []}]
        return stats, {"total_frames": 75, "cut_indices": [0, 40], "shots": shots, "stats": {}}

    def preload_engine(self, target: str) -> bool:
        self.preloads.append(target)
        return True

    def cleanup_job(self, _stage_job_id: str) -> None:
        pass


class _LocalWavStubWorker(_StubWorker):
    """In-process worker that can write the background stem straight to disk."""

    writes_wav = True

    def prepare_media_and_stems(
        self, _video: bytes, *, stage_job_id: str, bg_wav_out_path: Path | None = None, **_kw: Any
    ):
        assert bg_wav_out_path is not None
        if self.writes_wav:
            _write_silent_wav(bg_wav_out_path)
        return b"", *self._stage1_results()


def _client(worker: Any) -> GPUClient:
    return GPUClient(_worker=worker, backend_name="stub_gpu")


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
    assert [p.name for p in tmp_path.iterdir()] == [proxy.name]


def test_proxy_falls_back_to_libx264(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _record_ffmpeg(monkeypatch, failing=("h264_nvenc",))
    proxy = transcode_director_proxy(tmp_path / "in.mp4", tmp_path / "proxy.mp4")
    assert _codecs(calls) == ["h264_nvenc", "libx264"]
    assert all("-pix_fmt yuv420p -c:a aac" in " ".join(args) for args in calls)
    assert [p.name for p in tmp_path.iterdir()] == [proxy.name]


def test_failed_proxy_raises_and_leaves_no_partial_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _record_ffmpeg(monkeypatch, failing=("h264_nvenc", "libx264"))
    with pytest.raises(RuntimeError, match="Proxy transcode failed.*encoder failed"):
        transcode_director_proxy(tmp_path / "in.mp4", tmp_path / "proxy.mp4")
    assert list(tmp_path.iterdir()) == []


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
        def prepare_media_and_stems(self, _video: bytes, *, stage_job_id: str, bg_wav_out_path: Path | None = None, **_kw: Any):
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


def test_stage_does_not_preload_a_worker_that_dies_with_the_process(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    worker = _StubWorker(bg_flac)
    monkeypatch.setattr(stages_mod, "create_gpu_client", lambda _settings: _client(worker))
    run_prepare_stage(clip, tmp_path / "work", Settings())
    assert worker.preloads == []


def test_cli_prints_only_the_json_result_on_stdout(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(stages_mod, "create_gpu_client", lambda _settings: _client(_StubWorker(bg_flac)))
    assert cli_main(["prepare", str(clip), "--out", str(tmp_path / "work")]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["shots"] == 2
    assert "Prepare done" in captured.err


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


def test_prepare_forgets_the_face_choices_made_for_the_previous_video(
    fake_proxy: None, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    overrides = tmp_path / "face_overrides.json"
    overrides.write_text('{"assignments": [{"shot_id": 0, "speaker_id": "SPEAKER_00", "track_id": 1}]}', encoding="utf-8")
    run_prepare_stage(clip, tmp_path, Settings(), gpu_client=_client(_StubWorker(bg_flac)))
    assert not overrides.exists()


def _run_voice(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes, *, flagged: int
) -> tuple[_StubWorker, dict[str, Any]]:
    """Run prepare, then voice with a stubbed synthesis that reports `flagged` lines out of the timing band."""
    out = tmp_path / "out.wav"
    voice = SimpleNamespace(
        segment_placements={0: (0.2, 2.6)}, dubbed_audio_wav=out, dubbed_vocals_dry_wav=out, speaker_dry_tracks={},
        aligned_clips=[], gpu_cost_usd=0.0, flagged_count=flagged,
    )
    monkeypatch.setattr(stages_mod, "run_voice_synthesis", lambda *_a, **_k: voice)
    worker = _StubWorker(bg_flac)
    work_dir = tmp_path / "work"
    run_prepare_stage(clip, work_dir, Settings(), gpu_client=_client(worker))
    worker.preloads.clear()
    script = work_dir / "dub_script.vtt"
    unused = "NOTE speaker SPEAKER_01 | ref: 00:02.000-00:02.300 | voice: Boy without a cue\n\n"
    script.write_text(SCRIPT_VTT.replace("NOTE source", f"{unused}NOTE source"), encoding="utf-8")
    return worker, run_voice_stage(clip, script, work_dir, Settings(), gpu_client=_client(worker))


@pytest.mark.parametrize(
    ("ref", "message"),
    [
        ("00:01.000-00:01.600", "Speaker SPEAKER_00: `ref:` covers 0.6 s .* needs at least 0.8 s"),
        ("00:01.000-00:01.300, 00:02.000-00:02.400", "`ref:` covers 0.7 s"),
        ("00:02.500-00:04.000, 00:05.000-00:07.000", "`ref:` covers 0.5 s of the 3.0 s video"),
        ("00:01.000 to 00:02.500", "`ref:` covers 0 s .* Write spans as MM:SS.mmm-MM:SS.mmm"),
        ("00:01.000-00:03.000, 00:05.500-00:04.000", "`ref:` span 00:05.500-00:04.000 must end after it starts"),
    ],
)
def test_voice_rejects_an_unusable_clone_reference_before_gpu_work(
    tmp_path: Path, clip: Path, ref: str, message: str
) -> None:
    script = tmp_path / "dub_script.vtt"
    script.write_text(SCRIPT_VTT.replace("00:00.200-00:01.500", ref), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        run_voice_stage(clip, script, tmp_path / "work", Settings(), gpu_client=_client(object()))


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("¡Eres una estrella del rock and roll!", "<cough>", r"SPEAKER_00 at 0\.2 s has nothing to speak: '<cough>.*<laugh>"),
        ("¡Eres una estrella del rock and roll!", "<cough>...", r"SPEAKER_00 at 0\.2 s has nothing to speak: '<cough>.*<laugh>"),
        ("tgt=es", "tgt=Spanish", "No bundled native anchor for target_lang='Spanish'"),
        ("00:00:00.200 --> 00:00:02.600", "00:00:20.200 --> 00:00:22.600", r"cue at 20\.2 s starts after the end of the 3\.0 s video"),
    ],
)
def test_voice_rejects_an_unusable_script_before_gpu_work(
    tmp_path: Path, clip: Path, old: str, new: str, message: str
) -> None:
    script = tmp_path / "dub_script.vtt"
    script.write_text(SCRIPT_VTT.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        run_voice_stage(clip, script, tmp_path / "work", Settings(), gpu_client=_client(object()))


def test_voice_rejects_a_clone_reference_without_speech(
    fake_proxy: None, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    script = tmp_path / "dub_script.vtt"
    script.write_text(SCRIPT_VTT.replace("00:00.200-00:01.500", "00:02.000-00:03.000"), encoding="utf-8")
    worker = _StubWorker(bg_flac)
    with pytest.raises(ValueError, match="Speaker SPEAKER_00: nobody speaks in the `ref:` spans"):
        run_voice_stage(clip, script, tmp_path / "work", Settings(), gpu_client=_client(worker))


def test_voice_finds_the_background_of_a_moved_work_folder_or_stops(
    fake_proxy: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clip: Path, bg_flac: bytes
) -> None:
    worker, _res = _run_voice(monkeypatch, tmp_path, clip, bg_flac, flagged=1)
    moved = (tmp_path / "work").rename(tmp_path / "moved")
    backgrounds: list[Path] = []
    synthesis = stages_mod.run_voice_synthesis
    monkeypatch.setattr(
        stages_mod, "run_voice_synthesis", lambda segs, bg, *a, **k: backgrounds.append(bg) or synthesis(segs, bg, *a, **k)
    )
    run_voice_stage(clip, moved / "dub_script.vtt", moved, Settings(), gpu_client=_client(worker))
    assert backgrounds == [moved / "bg_stem.wav"]

    backgrounds[0].unlink()
    with pytest.raises(FileNotFoundError, match="bg_stem.wav.*Run `libredub prepare"):
        run_voice_stage(clip, moved / "dub_script.vtt", moved, Settings(), gpu_client=_client(worker))
    with pytest.raises(FileNotFoundError, match="bg_stem.wav.*Run `libredub prepare"):
        run_render_stage(clip, moved, Settings(), nle_bundle=True, gpu_client=_client(worker))
    _write_silent_wav(tmp_path / "out.wav")
    res = run_render_stage(clip, moved, Settings(), gpu_client=_client(worker))  # the mix already has the background
    assert Path(res["final_dubbed_mp4"]).exists()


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


@pytest.fixture
def gpu_worker(monkeypatch: pytest.MonkeyPatch) -> Iterator[LibreDubWorker]:
    def _stems(_src: Path, _seps: Any, *, clean_vocals_16k_path: Path, bg_wav_out_path: Path | None = None, **_kw: Any):
        clean_vocals_16k_path.write_bytes(b"16k")
        if bg_wav_out_path is None:
            return b"fLaC", {"total_s": 1.0}
        bg_wav_out_path.write_bytes(b"RIFF")
        return b"", {"total_s": 1.0}

    def _tracks(_video: str, *_models: Any, wait_clean_vocals_fn: Any) -> dict[str, Any]:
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
    w = LibreDubWorker(gpu_profile=build_gpu_profile(name="RTX 5090", total_vram_gib=32.0, cc_major=12, cc_minor=0))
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
    loading = threading.Event()
    monkeypatch.setattr(worker_mod, "_load_tbdub_pipeline", lambda **_k: (loading.set(), ("pipeline", "prompt"))[1])
    monkeypatch.setattr(worker_mod, "build_fast_dit_engine", lambda *_a, **_k: "fast_fn")
    with gpu_worker._gpu_lock:
        assert gpu_worker.preload_engine("tbdub") is True
        assert not loading.wait(0.5)
    _join_preload("tbdub")
    assert gpu_worker._active_engine == "tbdub" and gpu_worker._tbdub_fast_fn == "fast_fn"


class _Pipeline:
    pass


def test_failed_tbdub_load_releases_the_half_loaded_pipeline(
    gpu_worker: LibreDubWorker, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    alive: weakref.WeakSet[_Pipeline] = weakref.WeakSet()
    alive_at: dict[str, list[int]] = {"load": [], "empty_cache": []}

    def _load(**_k: Any) -> tuple[_Pipeline, str]:
        alive_at["load"].append(len(alive))
        pipeline = _Pipeline()
        alive.add(pipeline)
        return pipeline, "prompt"

    def _fail(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("CUDA out of memory")

    cuda = SimpleNamespace(
        is_available=lambda: True, empty_cache=lambda: alive_at["empty_cache"].append(len(alive)), ipc_collect=lambda: None
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(worker_mod, "_load_tbdub_pipeline", _load)
    monkeypatch.setattr(worker_mod, "build_fast_dit_engine", _fail)
    monkeypatch.setattr(worker_mod, "_decode_video_frames_rgb", lambda _path: [])

    assert gpu_worker.preload_engine("tbdub") is True
    _join_preload("tbdub")
    assert gpu_worker._active_engine == "idle" and not gpu_worker._gpu_lock.locked()
    assert alive_at["empty_cache"][-1] == 0

    # Every retried render starts without the pipeline of the failed one.
    video_25fps = gpu_worker._stage_job("j1", b"V")[1]
    video_25fps.write_bytes(b"25fps")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="out of memory"):
            gpu_worker.run_lipsync_slice(b"", [], {}, stage_job_id="j1")
    assert alive_at["load"] == [0, 0, 0]
