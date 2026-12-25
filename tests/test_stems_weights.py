"""Stage 1 stems (vocal envelope, crowd gate, direct WAV output) and parallel weight downloads."""

from __future__ import annotations

import io
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from libredub.common.ffmpeg import run_ffmpeg
from libredub.gpu import weights
from libredub.stage1_prepare import gpu_stems
from libredub.stage1_prepare.windows import extract_vocal_windows_from_envelope
from libredub.stage3_voice.anchors import ANCHORS_DIR

SR = 44100


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LIBREDUB_CROWD_SEP", raising=False)


@pytest.fixture
def sf_formats(monkeypatch) -> list[str]:
    """Record the format of every `soundfile.write`; stands in for soundfile where it is not installed."""
    formats: list[str] = []
    try:
        import soundfile as sf
    except ImportError:
        sf = types.ModuleType("soundfile")

        def _read(path, dtype, always_2d):
            rate, pcm = wavfile.read(path)
            return pcm.astype(np.float32) / 32768.0, rate

        def _write(path, data, rate, subtype=None, format=None):
            assert subtype == "PCM_16"
            pcm = np.round(np.clip(data, -1.0, 32767 / 32768) * 32768.0).astype(np.int16)
            with open(path, "wb") as fh:  # content is always WAV, whatever the requested format
                wavfile.write(fh, rate, pcm)

        sf.read, sf.write = _read, _write
        monkeypatch.setitem(sys.modules, "soundfile", sf)

    real_write = sf.write

    def _recording_write(path, data, rate, subtype=None, format=None):
        formats.append(format or Path(path).suffix.lstrip(".").upper())
        real_write(path, data, rate, subtype=subtype, format=format)

    monkeypatch.setattr(sf, "write", _recording_write)
    return formats


def _db(level: float) -> float:
    return 10.0 ** (level / 20.0)


def _stereo(mono: np.ndarray) -> np.ndarray:
    return np.repeat(mono.astype(np.float32)[:, None], 2, axis=1)


def _tone(dur_s: float, rms_db: float, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(dur_s * SR)) / SR
    return (np.sqrt(2.0) * _db(rms_db) * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _noise(dur_s: float, rms_db: float, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(dur_s * SR)) * _db(rms_db)).astype(np.float32)


def _speech(dur_s: float = 6.0, rms_db: float = -20.0) -> np.ndarray:
    """1.2 s of voice then 0.8 s of pause, repeating."""
    x = _tone(dur_s, rms_db)
    x[(np.arange(len(x)) / SR) % 2.0 >= 1.2] = 0.0
    return x


class _FakeSeparator:
    """Writes fixed stems named the way audio-separator names them."""

    def __init__(self, stems: dict[str, np.ndarray]) -> None:
        self.stems = stems
        self.output_dir = ""
        self.model_instance = types.SimpleNamespace(output_dir="")
        self.calls = 0

    def separate(self, path: str) -> list[str]:
        self.calls += 1
        names = []
        for tag, wav in self.stems.items():
            name = f"{Path(path).stem}_({tag})_fake.wav"
            pcm = np.round(np.clip(wav, -1, 1) * 32767).astype(np.int16)
            wavfile.write(Path(self.model_instance.output_dir) / name, SR, pcm)
            names.append(name)
        return names


class _FakeDenoiser:
    """Passes speech through and reports a fixed room tone as noise."""

    def __init__(self, room: np.ndarray | None = None) -> None:
        self.room = room
        self.seen: np.ndarray | None = None

    def denoise_stereo(self, wav):
        self.seen = wav
        room = np.zeros_like(wav) if self.room is None else self.room
        return wav - room, room


def _scene(crowd_db: float | None, dur_s: float = 6.0):
    """Speech over quiet music (< -34 dB, so the crowd is attenuated in the background) plus optional crowd."""
    speech = _stereo(_speech(dur_s))
    music = _stereo(_tone(dur_s, -50.0, hz=90.0))
    crowd = _stereo(_noise(dur_s, crowd_db)) if crowd_db is not None else np.zeros_like(speech)
    sep1 = _FakeSeparator({"Vocals": speech + crowd, "Instrumental": music})
    sep2 = _FakeSeparator({"crowd": crowd, "other": speech})
    return speech, music, crowd, sep1, sep2


def _source(tmp_path: Path, wav: np.ndarray) -> Path:
    path = tmp_path / "source.wav"
    wavfile.write(path, SR, np.round(np.clip(wav, -1, 1) * 32767).astype(np.int16))
    return path


def test_rms_envelope_db_levels_frame_count_and_floor() -> None:
    wav = _stereo(np.concatenate([_tone(1.0, -20.0, hz=200.0), np.zeros(SR), _tone(1.0, -45.0, hz=200.0)]))
    env = gpu_stems._rms_envelope_db(wav, SR)
    assert len(env) == 75
    assert np.allclose(env[:25], -20.0, atol=0.1)
    assert env[30:45] == [-120.0] * 15
    assert np.allclose(env[50:], -45.0, atol=0.1)
    assert gpu_stems._rms_envelope_db(wav[:100], SR) == []


def test_crowd_never_leaks_into_vocal_envelope(tmp_path, sf_formats) -> None:
    speech, music, crowd, sep1, sep2 = _scene(crowd_db=-25.0)
    _, stats = gpu_stems._run_stems_impl(
        _source(tmp_path, speech + music + crowd),
        (sep1, lambda: sep2, _FakeDenoiser()),
        clean_vocals_44k_path=tmp_path / "clean.wav",
    )
    assert sep2.calls == 1
    env = np.array(stats["vocal_env_25hz_db"])
    assert np.allclose(env[5:25], -20.0, atol=0.2)
    # 30% of a -25 dB crowd would sit near -35 dB in the pauses.
    assert env[32:48].max() < -90.0
    assert extract_vocal_windows_from_envelope(env.tolist()) == [(0.0, 1.2), (2.0, 3.2), (4.0, 5.2)]


def test_soft_chuckle_stays_inside_vocal_window() -> None:
    chuckle = _tone(0.6, -46.0)  # 26 dB below speech
    wav = _stereo(np.concatenate([_tone(2.0, -20.0), chuckle, np.zeros(2 * SR, np.float32)]))
    windows = extract_vocal_windows_from_envelope(gpu_stems._rms_envelope_db(wav, SR))
    assert windows == [(0.0, 2.6)]


def test_crowd_gate_skips_clean_studio_speech() -> None:
    wav = _stereo(_speech(8.0) + _noise(8.0, -65.0))
    assert gpu_stems._should_run_crowd_pass(wav, SR) is False


def _laughter(dur_s: float, rms_db: float) -> np.ndarray:
    """20 people going "ha ha" at their own pitch and pace."""
    rng = np.random.default_rng(0)
    t = np.arange(int(dur_s * SR)) / SR
    x = np.zeros(len(t))
    for hz, bursts_per_s, phase in rng.uniform((130, 4, 0), (380, 6, 1), (20, 3)):
        pulses = np.cumsum(hz * (1 + 0.15 * np.sin(2 * np.pi * (t + phase)))) / SR % 1 < 0.1
        x += (pulses - 0.1) * np.maximum(np.sin(2 * np.pi * (bursts_per_s * t + phase)), 0)
    return x / np.sqrt(np.mean(x**2)) * _db(rms_db)


@pytest.mark.parametrize(
    ("crowd", "at_s", "level_db"),
    [(_noise, 13.2, -22.0), (_noise, 17.0, -22.0), (_noise, 13.2, -38.0), (_laughter, 20.0, -22.0)],
)
def test_crowd_gate_runs_for_brief_applause_or_laughter_in_a_clean_clip(crowd, at_s, level_db) -> None:
    clip = np.concatenate([_speech(20.0), np.zeros(4 * SR)]) + _noise(24.0, -70.0)
    at = int(at_s * SR)
    clip[at : at + 3 * SR] += crowd(3.0, level_db)
    assert gpu_stems._should_run_crowd_pass(_stereo(clip), SR) is True


def test_crowd_gate_does_not_take_hoarse_voices_for_a_crowd(tmp_path) -> None:
    parts = []
    for name in ("en-US_m", "ca-ES_m", "pl-PL_f"):  # bundled voices with an unclear pitch
        run_ffmpeg(["-i", str(ANCHORS_DIR / f"{name}.flac"), "-ar", str(SR), str(tmp_path / f"{name}.wav")])
        parts += [wavfile.read(tmp_path / f"{name}.wav")[1] / 32768.0, np.zeros(2 * SR)]
    assert gpu_stems._should_run_crowd_pass(_stereo(np.concatenate(parts)), SR) is False


@pytest.mark.parametrize("bed_db", [-30.0, -40.0, -48.0])
def test_crowd_gate_runs_over_continuous_bed(bed_db) -> None:
    assert gpu_stems._should_run_crowd_pass(_stereo(_speech(8.0) + _noise(8.0, bed_db)), SR) is True


def test_crowd_gate_runs_when_pauses_are_not_far_below_speech() -> None:
    # Quiet floor (-60 dB) but only 20 dB under equally quiet speech.
    wav = _stereo(_speech(8.0, rms_db=-40.0) + _noise(8.0, -60.0))
    assert gpu_stems._should_run_crowd_pass(wav, SR) is True


def test_crowd_gate_is_not_fooled_by_silent_padding() -> None:
    crowd_clip = _speech(8.0) + _noise(8.0, -35.0)
    padded = np.concatenate([np.zeros(4 * SR), crowd_clip, np.zeros(4 * SR)])
    assert gpu_stems._should_run_crowd_pass(_stereo(padded), SR) is True


def test_crowd_gate_sees_out_of_phase_stereo_crowd() -> None:
    crowd = _noise(8.0, -35.0)
    wav = _stereo(_speech(8.0)) + np.stack([crowd, -crowd], axis=1)
    assert gpu_stems._should_run_crowd_pass(wav, SR) is True


def test_crowd_gate_runs_on_short_or_empty_clips() -> None:
    assert gpu_stems._should_run_crowd_pass(_stereo(_speech(2.8)), SR) is True
    assert gpu_stems._should_run_crowd_pass(np.zeros((0, 2), np.float32), SR) is True
    assert gpu_stems._should_run_crowd_pass(np.zeros((5 * SR, 2), np.float32), SR) is True


def test_crowd_gate_env_overrides(monkeypatch) -> None:
    clean = _stereo(_speech(8.0))
    noisy = _stereo(_speech(8.0) + _noise(8.0, -30.0))
    monkeypatch.setenv("LIBREDUB_CROWD_SEP", " ON ")
    assert gpu_stems._should_run_crowd_pass(clean, SR) is True
    monkeypatch.setenv("LIBREDUB_CROWD_SEP", "off")
    assert gpu_stems._should_run_crowd_pass(noisy, SR) is False
    monkeypatch.setenv("LIBREDUB_CROWD_SEP", "bogus")
    assert weights.crowd_sep_mode() == "auto"


def test_denoiser_does_not_repeat_a_tail_the_previous_chunk_already_covers() -> None:
    torch = pytest.importorskip("torch")
    denoiser = object.__new__(gpu_stems._ResembleDenoiser)
    denoiser.device, denoiser.window = "cpu", torch.hann_window(1680)

    def _net(x):
        # Keeps everything (mask 1, unchanged phase) in a long chunk, and removes everything in a fragment under 2 s
        mask, imag = torch.full_like(x[:, 0], 20.0 if x.shape[-1] > 210 else -20.0), torch.zeros_like(x[:, 0])
        return torch.stack([mask, imag, torch.full_like(imag, 20.0)], dim=1)

    denoiser.net = _net
    wav = _stereo(_tone(9.6, -20.0))
    dry, noise = denoiser.denoise_stereo(wav)
    body = slice(0, -1680)  # the last STFT window is never exact
    assert np.allclose(dry[body], wav[body], atol=1e-3) and np.allclose(noise[body], 0.0, atol=1e-3)


def test_write_mono_16k_wav(tmp_path, sf_formats) -> None:
    dur_s = 2.5
    t = np.arange(int(dur_s * SR)) / SR
    left = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    out = tmp_path / "nested" / "out.wav"
    gpu_stems._write_mono_16k_wav(np.stack([left, np.zeros_like(left)], axis=1).astype(np.float32), out)

    rate, pcm = wavfile.read(out)
    assert rate == 16000
    assert pcm.dtype == np.int16 and pcm.ndim == 1
    assert abs(len(pcm) - dur_s * 16000) <= 1
    mid = pcm[4000:-4000].astype(np.float64) / 32768.0
    assert np.sqrt(np.mean(mid**2)) == pytest.approx(0.25 / np.sqrt(2.0), rel=0.01)  # mean of L and R
    peak_hz = np.argmax(np.abs(np.fft.rfft(mid))) * 16000 / len(mid)
    assert peak_hz == pytest.approx(440.0, abs=1.0)


def test_bg_wav_out_path_writes_wav_and_skips_flac(tmp_path, sf_formats) -> None:
    speech, music, crowd, sep1, sep2 = _scene(crowd_db=-30.0)
    room = _stereo(_noise(6.0, -60.0, seed=7))
    bg_path = tmp_path / "out" / "bg_stem.wav"
    bg_bytes, _ = gpu_stems._run_stems_impl(
        _source(tmp_path, speech + music + crowd),
        (sep1, lambda: sep2, _FakeDenoiser(room)),
        clean_vocals_44k_path=tmp_path / "clean_44k.wav",
        clean_vocals_16k_path=tmp_path / "clean_16k.wav",
        asr_vocals_16k_path=tmp_path / "asr_16k.wav",
        bg_wav_out_path=bg_path,
    )
    assert bg_bytes == b""
    assert "FLAC" not in sf_formats
    rate, bg = wavfile.read(bg_path)
    assert rate == 44100 and bg.dtype == np.int16 and bg.shape == speech.shape
    assert np.allclose(bg / 32768.0, music + 0.70 * crowd + room, atol=3e-4)
    _, clean = wavfile.read(tmp_path / "clean_44k.wav")
    assert np.allclose(clean / 32768.0, speech - room, atol=3e-4)
    # White noise loses 10*log10(16/44.1) = 4.4 dB at 16 kHz: the -60 dB room tone, and the -30 dB crowd for ASR.
    for name, pause_db in (("clean_16k.wav", -64.4), ("asr_16k.wav", -34.4)):
        rate_16k, pcm = wavfile.read(tmp_path / name)
        assert rate_16k == 16000 and len(pcm) == 6 * 16000
        for start_s, end_s, level_db in ((0.1, 1.1, -20.0), (1.3, 1.9, pause_db)):
            part = pcm[int(start_s * 16000) : int(end_s * 16000)] / 32768.0
            assert 20.0 * np.log10(np.sqrt(np.mean(part**2)) + 1e-12) == pytest.approx(level_db, abs=0.5)


def test_default_output_is_still_flac_bytes(tmp_path, sf_formats) -> None:
    speech, music, crowd, sep1, sep2 = _scene(crowd_db=-30.0)
    bg_bytes, _ = gpu_stems._run_stems_impl(
        _source(tmp_path, speech + music + crowd),
        (sep1, lambda: sep2, _FakeDenoiser()),
        clean_vocals_44k_path=tmp_path / "clean.wav",
    )
    assert sf_formats.count("FLAC") == 1
    bg, _ = sys.modules["soundfile"].read(io.BytesIO(bg_bytes), dtype="float32", always_2d=True)
    assert np.allclose(bg, music + 0.70 * crowd, atol=3e-4)


def test_clean_clip_never_loads_lazy_crowd_model(tmp_path, sf_formats) -> None:
    speech, music, _, sep1, _ = _scene(crowd_db=None)
    denoiser = _FakeDenoiser()

    def _loader():
        raise AssertionError("crowd model must not load for a clean clip")

    gpu_stems._run_stems_impl(
        _source(tmp_path, speech + music),
        (sep1, _loader, denoiser),
        clean_vocals_44k_path=tmp_path / "clean.wav",
    )
    assert np.allclose(denoiser.seen, speech, atol=1e-4)  # Pass 3 receives the Pass-1 vocals


def test_noisy_clip_loads_lazy_crowd_model(tmp_path, sf_formats) -> None:
    speech, music, crowd, sep1, sep2 = _scene(crowd_db=-30.0)
    gpu_stems._run_stems_impl(
        _source(tmp_path, speech + music + crowd),
        (sep1, lambda: sep2, _FakeDenoiser()),
        clean_vocals_44k_path=tmp_path / "clean.wav",
    )
    assert sep2.calls == 1


@pytest.mark.parametrize(
    ("container", "gap_s", "beep_s"),
    [("mp4", 0.5, 0.5), ("ts", 0.5, 0.5), ("mkv", 0.03, 0.0)],  # a gap below one video frame leaves the audio as it is
)
def test_audio_that_starts_after_the_video_keeps_its_time(tmp_path, sf_formats, container, gap_s, beep_s) -> None:
    source = tmp_path / f"source.{container}"
    run_ffmpeg([
        "-f", "lavfi", "-i", "color=s=64x64:r=25:d=1", "-itsoffset", str(gap_s), "-f", "lavfi", "-i", "sine=d=0.3",
        "-map", "0", "-map", "1", "-map", "1", "-bsf:a:1", "noise=drop=1",  # recordings can declare a track and leave it empty
        "-c:v", "libx264", "-c:a", "mp2", str(source),
    ])
    speech, _, _, sep1, _ = _scene(crowd_db=None)
    heard = []
    separate = sep1.separate
    sep1.separate = lambda path: heard.append(wavfile.read(path)[1][:, 0]) or separate(path)
    gpu_stems._run_stems_impl(source, (sep1, None, _FakeDenoiser()), clean_vocals_44k_path=tmp_path / "clean.wav")
    assert np.argmax(np.abs(heard[0]) > 1000) / SR == pytest.approx(beep_s, abs=0.015)


def test_build_separators_defers_crowd_model(monkeypatch, tmp_path) -> None:
    loaded: list[str] = []

    class _Separator:
        def __init__(self, **_kwargs):
            pass

        def load_model(self, model_filename):
            loaded.append(model_filename)

    _install_fake_separator(monkeypatch, _Separator)
    monkeypatch.setenv("LIBREDUB_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(gpu_stems, "ensure_vision_asd_weights", lambda: (None, None, tmp_path / "den.pt"))
    monkeypatch.setattr(gpu_stems, "_ResembleDenoiser", lambda *_a, **_k: "denoiser")

    _, load_crowd, denoiser = gpu_stems._build_stems_separators()
    assert denoiser == "denoiser"
    assert loaded == [weights.MUSIC_STEM_CKPT]
    assert isinstance(load_crowd(), _Separator)
    assert loaded == [weights.MUSIC_STEM_CKPT, weights.CROWD_STEM_CKPT]


def _install_fake_separator(monkeypatch, cls) -> None:
    pkg = types.ModuleType("audio_separator")
    mod = types.ModuleType("audio_separator.separator")
    mod.Separator = cls
    pkg.separator = mod
    monkeypatch.setitem(sys.modules, "audio_separator", pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", mod)


@pytest.fixture
def stems_downloads(monkeypatch, tmp_path):
    """Fake audio-separator whose downloads finish only once `parties` of them overlap."""
    state = types.SimpleNamespace(events=[], barrier=threading.Barrier(1))

    class _Separator:
        def __init__(self, model_file_dir):
            self.dir = Path(model_file_dir)

        def list_supported_model_files(self):
            state.events.append("index")

        def download_model_files(self, ckpt):
            state.barrier.wait(timeout=5)
            state.events.append(ckpt)
            (self.dir / ckpt).write_bytes(b"x")

    _install_fake_separator(monkeypatch, _Separator)
    monkeypatch.setenv("LIBREDUB_MODELS_DIR", str(tmp_path))
    return state


def test_stems_weights_download_in_parallel_after_shared_index(stems_downloads) -> None:
    stems_downloads.barrier = threading.Barrier(2)
    weights.ensure_stems_weights()
    assert stems_downloads.events[0] == "index"
    assert set(stems_downloads.events[1:]) == {weights.MUSIC_STEM_CKPT, weights.CROWD_STEM_CKPT}
    weights.ensure_stems_weights()  # everything is present now
    assert len(stems_downloads.events) == 3


def test_stems_weights_can_exclude_crowd(stems_downloads, monkeypatch) -> None:
    stems_dir = weights.ensure_stems_weights(include_crowd=False)
    assert stems_downloads.events == [weights.MUSIC_STEM_CKPT]
    (stems_dir / weights.MUSIC_STEM_CKPT).unlink()
    monkeypatch.setenv("LIBREDUB_CROWD_SEP", "off")
    weights.ensure_stems_weights()
    assert stems_downloads.events == [weights.MUSIC_STEM_CKPT] * 2


def _sparse(path, size: int) -> None:
    with open(path, "wb") as fh:
        fh.truncate(size)


def _install_fake_hf(monkeypatch, download) -> None:
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)


def test_vision_weights_download_in_parallel(monkeypatch, tmp_path) -> None:
    barrier = threading.Barrier(3)
    urls: list[str] = []

    def _retrieve(url, dst):
        barrier.wait(timeout=5)
        urls.append(url)
        _sparse(dst, 60_000_000)

    monkeypatch.setenv("LIBREDUB_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(weights.urllib.request, "urlretrieve", _retrieve)
    monkeypatch.setattr(weights, "_fetch_resemble_denoiser", lambda dst: _retrieve("denoiser", dst))
    paths = weights.ensure_vision_asd_weights()
    assert [p.name for p in paths] == ["retinaface_r34.pth", "light_asd_talkset.model", "resemble_denoiser.pt"]
    assert all(p.exists() for p in paths)
    assert sorted(urls) == sorted([weights.RETINAFACE_R34_URL, weights.LIGHT_ASD_URL, "denoiser"])
    weights.ensure_vision_asd_weights()
    assert len(urls) == 3


def test_denoiser_is_sliced_from_hugging_face_checkpoint(monkeypatch, tmp_path) -> None:
    saved: list[dict] = []

    class _Tensor:
        def cpu(self):
            return self

    def _save(state_dict, dst):
        saved.append(state_dict)
        _sparse(dst, 21_000_000)

    torch = types.ModuleType("torch")
    torch.load = lambda *_a, **_k: {"module": {"denoiser.net.a": _Tensor(), "other.b": _Tensor()}}
    torch.save = _save
    monkeypatch.setitem(sys.modules, "torch", torch)
    _install_fake_hf(monkeypatch, lambda **_k: "raw.pt")

    den_path = tmp_path / "resemble_denoiser.pt"
    weights._fetch_resemble_denoiser(den_path)
    assert [list(sd) for sd in saved] == [["a"]]
    assert den_path.stat().st_size == 21_000_000


def test_tbdub_weights_download_in_parallel_and_skip_present(monkeypatch, tmp_path) -> None:
    barrier = threading.Barrier(4)
    fetched: list[tuple[str, str]] = []

    def _download(repo_id, filename, local_dir):
        barrier.wait(timeout=5)
        fetched.append((repo_id, filename))
        (Path(local_dir) / filename).write_bytes(b"x")

    _install_fake_hf(monkeypatch, _download)
    monkeypatch.setenv("LIBREDUB_MODELS_DIR", str(tmp_path))
    (tmp_path / "tbdub").mkdir()
    for name in ("config.json", "null_prompt_emb.pt", "Wan2.2_VAE.pth"):
        (tmp_path / "tbdub" / name).write_bytes(b"x")

    tbdub_dir, hubert_dir = weights.ensure_tbdub_weights()
    assert sorted(fetched) == [
        ("TaoLiveAIGC/TBDub", weights.TBDUB_TEACHER_CKPT),
        ("facebook/hubert-large-ll60k", "config.json"),
        ("facebook/hubert-large-ll60k", "preprocessor_config.json"),
        ("facebook/hubert-large-ll60k", "pytorch_model.bin"),
    ]
    assert (tbdub_dir, hubert_dir) == (tmp_path / "tbdub", tmp_path / "tbdub" / "hubert-large-ll60k")
    fetched.clear()
    weights.ensure_tbdub_weights()
    assert fetched == []


def test_failed_download_is_reported(stems_downloads) -> None:
    stems_downloads.barrier.abort()
    with pytest.raises(threading.BrokenBarrierError):
        weights.ensure_stems_weights()
