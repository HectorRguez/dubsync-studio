"""Ungated model weight management for single-GPU LibreDub (16 GB+ CUDA GPUs).

Uses `LIBREDUB_MODELS_DIR` if set, otherwise `/models` (or `./models` if present).
"""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

if TYPE_CHECKING:
    from libredub.gpu.profile import GPUProfile

RETINAFACE_R34_URL = (
    "https://github.com/yakhyo/retinaface-pytorch/releases/download/v0.0.1/retinaface_r34.pth"
)
LIGHT_ASD_URL = (
    "https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/main/weight/finetuning_TalkSet.model"
)
MUSIC_STEM_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
CROWD_STEM_CKPT = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
TBDUB_TEACHER_CKPT = "tbdub_teacher.safetensors"

DRAMA3_GGUF_REPO = "Jmica/Drama-3-GGUF"
DRAMA3_GGUF_FILENAME = "drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"
INDUCTOR_CACHE_SUBDIR = "inductor_cache_sm120_pt211"
AUDIOCPP_SERVER_BIN = os.environ.get("AUDIOCPP_SERVER_BIN", "/opt/audio.cpp/build/bin/audiocpp_server")


def models_root() -> Path:
    """Resolve persistent model weight directory (`LIBREDUB_MODELS_DIR` or `/models`)."""
    env_dir = (os.environ.get("LIBREDUB_MODELS_DIR") or os.environ.get("DUBSYNC_MODELS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    if Path("/models").exists():
        return Path("/models")
    return Path.cwd() / "models"


def crowd_sep_mode() -> str:
    """Crowd separation mode from `LIBREDUB_CROWD_SEP`: `auto` (default, also for unknown values), `on`, or `off`."""
    mode = os.environ.get("LIBREDUB_CROWD_SEP", "auto").strip().lower()
    return mode if mode in ("on", "off") else "auto"


def _run_parallel(tasks: Sequence[Callable[[], object]]) -> None:
    """Run download tasks concurrently; re-raises the first failure once every task has finished."""
    if not tasks:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(task) for task in tasks]
    for future in futures:
        future.result()


def _download_url(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    urllib.request.urlretrieve(url, str(tmp))
    tmp.replace(dst)


def drama3_gguf_filename() -> str:
    env_fn = (os.environ.get("LIBREDUB_DRAMA3_GGUF_FILENAME") or "").strip()
    return env_fn or DRAMA3_GGUF_FILENAME


def drama3_gguf_path() -> Path:
    custom = (os.environ.get("LIBREDUB_DRAMA3_GGUF_DIR") or os.environ.get("DUBSYNC_DRAMA3_GGUF_DIR") or "").strip()
    base = Path(custom) if custom else (models_root() / "jmica_gguf")
    return base / drama3_gguf_filename()


def inductor_cache_dir(profile: "GPUProfile | None" = None) -> Path:
    subdir = profile.inductor_cache_subdir() if profile is not None else INDUCTOR_CACHE_SUBDIR
    p = models_root() / subdir
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_stems_weights(include_crowd: bool = True) -> Path:
    """Ensure the BS-RoFormer Music checkpoint and, unless excluded, the Mel-Band RoFormer Crowd one exist.

    `LIBREDUB_CROWD_SEP=off` always excludes the crowd checkpoint, since nothing would use it.
    """
    from audio_separator.separator import Separator

    stems_dir = models_root() / "audio_separator"
    stems_dir.mkdir(parents=True, exist_ok=True)
    ckpts = [MUSIC_STEM_CKPT]
    if include_crowd and crowd_sep_mode() != "off":
        ckpts.append(CROWD_STEM_CKPT)
    missing = [(ckpt, Separator(model_file_dir=str(stems_dir))) for ckpt in ckpts if not (stems_dir / ckpt).exists()]
    if len(missing) > 1:
        # Every download first fetches the shared model index to one per-process temp path, so
        # cache it before the threads start or they would overwrite each other's copy.
        missing[0][1].list_supported_model_files()
    _run_parallel([lambda sep=sep, ckpt=ckpt: sep.download_model_files(ckpt) for ckpt, sep in missing])
    return stems_dir


_DENOISER_MIN_BYTES = 10_000_000


def _fetch_resemble_denoiser(den_path: Path) -> None:
    """Fetch the 21 MB denoiser from `LIBREDUB_RESEMBLE_DENOISER_URL`, else slice it out of the full HF checkpoint."""
    url = (os.environ.get("LIBREDUB_RESEMBLE_DENOISER_URL") or "").strip()
    if url:
        try:
            _download_url(url, den_path)
            if den_path.stat().st_size >= _DENOISER_MIN_BYTES:
                return
            reason = f"only {den_path.stat().st_size} bytes"
        except (OSError, ValueError) as exc:
            reason = type(exc).__name__
        print(f"[weights] LIBREDUB_RESEMBLE_DENOISER_URL download failed ({reason}); using Hugging Face.", flush=True)

    import torch
    from huggingface_hub import hf_hub_download

    raw_ckpt = hf_hub_download(
        repo_id="ResembleAI/resemble-enhance",
        filename="enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt",
    )
    full_sd = torch.load(raw_ckpt, map_location="cpu", weights_only=False)
    mod = full_sd.get("module", full_sd)
    den_sd = {k[len("denoiser.net."):]: v.cpu() for k, v in mod.items() if k.startswith("denoiser.net.")}
    tmp = den_path.with_suffix(".pt.tmp")
    torch.save(den_sd, str(tmp))
    tmp.replace(den_path)


def ensure_vision_asd_weights() -> tuple[Path, Path, Path]:
    """Ensure RetinaFace-R34, Light-ASD, and Resemble-Enhance speech denoiser weights exist."""
    dst_dir = models_root() / "tbdub"
    dst_dir.mkdir(parents=True, exist_ok=True)
    retina_path = dst_dir / "retinaface_r34.pth"
    asd_path = dst_dir / "light_asd_talkset.model"
    den_path = dst_dir / "resemble_denoiser.pt"

    def _missing(path: Path, min_bytes: int) -> bool:
        return not path.exists() or path.stat().st_size < min_bytes

    tasks: list[Callable[[], object]] = []
    if _missing(retina_path, 50_000_000):
        tasks.append(lambda: _download_url(RETINAFACE_R34_URL, retina_path))
    if _missing(asd_path, 2_000_000):
        tasks.append(lambda: _download_url(LIGHT_ASD_URL, asd_path))
    if _missing(den_path, _DENOISER_MIN_BYTES):
        tasks.append(lambda: _fetch_resemble_denoiser(den_path))
    _run_parallel(tasks)

    return retina_path, asd_path, den_path


def ensure_openvoice_v2_weights(root: Path | None = None) -> tuple[Path, Path, Path]:
    """Ensure MIT OpenVoice v2 source + converter weights (~131 MB) exist."""
    from huggingface_hub import hf_hub_download

    base = root or models_root()
    repo_dir = base / "openvoice_repo"
    ov_dir = base / "openvoice_v2"
    ov_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = ov_dir / "config.json"
    ckpt_p = ov_dir / "checkpoint.pth"

    if not (repo_dir / "openvoice" / "models.py").exists():
        tmp_repo = base / f".openvoice_repo_tmp_{os.getpid()}"
        if tmp_repo.exists():
            shutil.rmtree(tmp_repo, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/myshell-ai/OpenVoice.git", str(tmp_repo)],
            check=True,
        )
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        tmp_repo.rename(repo_dir)

    if not cfg_p.exists() or cfg_p.stat().st_size < 100:
        dl_cfg = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/config.json", local_dir=str(ov_dir)))
        if dl_cfg.resolve() != cfg_p.resolve():
            shutil.copy2(dl_cfg, cfg_p)
    if not ckpt_p.exists() or ckpt_p.stat().st_size < 50_000_000:
        dl_ckpt = Path(hf_hub_download("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", local_dir=str(ov_dir)))
        if dl_ckpt.resolve() != ckpt_p.resolve():
            shutil.copy2(dl_ckpt, ckpt_p)

    return repo_dir, cfg_p, ckpt_p


def ensure_drama3_weights() -> Path:
    """Ensure Jmica/Drama-3-GGUF V2 (~23.9 GB) exists."""
    from huggingface_hub import hf_hub_download

    gguf_path = drama3_gguf_path()
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    if not gguf_path.exists() or gguf_path.stat().st_size < 10_000_000_000:
        hf_hub_download(
            repo_id=DRAMA3_GGUF_REPO,
            filename=drama3_gguf_filename(),
            local_dir=str(gguf_path.parent),
        )
    return gguf_path


def ensure_tbdub_weights() -> tuple[Path, Path]:
    """Ensure ALL Stage 4 TBDub V1.1 Teacher + Wan2.2_VAE + HuBERT weights exist."""
    from huggingface_hub import hf_hub_download

    tbdub_dir = models_root() / "tbdub"
    # Backwards compatibility if a volume already populated `tbdub_student/`
    legacy_dir = models_root() / "tbdub_student"
    if legacy_dir.exists() and (legacy_dir / TBDUB_TEACHER_CKPT).exists() and not (tbdub_dir / TBDUB_TEACHER_CKPT).exists():
        tbdub_dir = legacy_dir

    hubert_dir = tbdub_dir / "hubert-large-ll60k"
    tbdub_dir.mkdir(parents=True, exist_ok=True)
    hubert_dir.mkdir(parents=True, exist_ok=True)

    hf_files = [
        ("TaoLiveAIGC/TBDub", "config.json", tbdub_dir),
        ("TaoLiveAIGC/TBDub", "null_prompt_emb.pt", tbdub_dir),
        ("TaoLiveAIGC/TBDub", TBDUB_TEACHER_CKPT, tbdub_dir),
        ("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", tbdub_dir),
        ("facebook/hubert-large-ll60k", "config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "preprocessor_config.json", hubert_dir),
        ("facebook/hubert-large-ll60k", "pytorch_model.bin", hubert_dir),
    ]
    _run_parallel(
        [
            lambda repo=repo, fn=fn, dst=dst: hf_hub_download(repo_id=repo, filename=fn, local_dir=str(dst))
            for repo, fn, dst in hf_files
            if not (dst / fn).exists()
        ]
    )
    return tbdub_dir, hubert_dir


def ensure_all_weights() -> dict[str, float | int]:
    """Download all ungated weights into `models_root()` (idempotent)."""
    t0 = time.monotonic()
    inductor_cache_dir()
    ensure_stems_weights()
    ensure_tbdub_weights()
    retina_p, asd_p, den_p = ensure_vision_asd_weights()
    _, _, ov_ckpt = ensure_openvoice_v2_weights()
    gguf_path = ensure_drama3_weights()
    return {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "models_dir": str(models_root()),
        "retinaface_bytes": retina_p.stat().st_size,
        "light_asd_bytes": asd_p.stat().st_size,
        "resemble_denoiser_bytes": den_p.stat().st_size,
        "openvoice_v2_bytes": ov_ckpt.stat().st_size,
        "drama3_gguf_bytes": gguf_path.stat().st_size,
    }
