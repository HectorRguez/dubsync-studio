"""Subprocess runner for executing ML stages inside isolated Python 3.11 uv virtual environments."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

LogCallback = Callable[[str], None]


class PipelineStageError(RuntimeError):
    """Raised when an isolated ML stage fails."""


def run_in_venv(
    venv_python: Path,
    script_code: str,
    payload: dict[str, Any],
    *,
    cwd: Path | None = None,
    extra_env: dict[str, str] | None = None,
    log_cb: LogCallback | None = None,
    stage_label: str = "worker",
) -> dict[str, Any]:
    """Execute a self-contained Python worker script inside an isolated uv venv.

    The script receives two CLI arguments:
      sys.argv[1]: path to input JSON payload
      sys.argv[2]: path where the script must write its JSON result
    """
    if not venv_python.exists():
        raise PipelineStageError(
            f"Isolated Python environment not found at {venv_python}. "
            "Run `bash backend/scripts/setup_venvs.sh` or set DUBSYNC_MOCK_PIPELINE=true."
        )

    with tempfile.TemporaryDirectory(prefix=f"dubsync_{stage_label}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        script_path = tmp_path / "worker.py"
        in_json = tmp_path / "input.json"
        out_json = tmp_path / "output.json"

        script_path.write_text(script_code, encoding="utf-8")
        in_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if extra_env:
            env.update(extra_env)

        cmd = [str(venv_python), str(script_path), str(in_json), str(out_json)]
        if log_cb:
            log_cb(f"[{stage_label}] Executing isolated worker: {venv_python}")

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        output_tail: list[str] = []
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            output_tail.append(line)
            if len(output_tail) > 80:
                output_tail.pop(0)
            if log_cb:
                log_cb(f"[{stage_label}] {line}")

        rc = proc.wait()
        if rc != 0:
            tail_text = "\n".join(output_tail[-25:])
            raise PipelineStageError(
                f"Stage '{stage_label}' exited with code {rc}.\nLast output:\n{tail_text}"
            )

        if not out_json.exists():
            raise PipelineStageError(
                f"Stage '{stage_label}' completed without writing result payload {out_json}."
            )

        return json.loads(out_json.read_text(encoding="utf-8"))
