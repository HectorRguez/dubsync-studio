"""Unit tests for the single-GPU 24-32 GB+ fast engine stack (`audio.cpp` Drama 3 + TBDub INT8/Sage2++)."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from drama3_engine import AudioCppDrama3Engine


def _load_parse_engine_mode():
    src = (DEPLOY_DIR / "modal_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_engine_mode":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "modal_worker.py", "exec"), {"Any": object}, ns)
            return ns["_parse_engine_mode"]
    raise AssertionError("_parse_engine_mode not found in deploy/modal_worker.py")


class TestFastEngineConfigs(unittest.TestCase):
    def test_audiocpp_drama3_32gb_and_24gb_configs(self) -> None:
        cfg_32 = json.loads((DEPLOY_DIR / "configs" / "drama3_audiocpp_rtx5090_32gb.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_32["backend"], "cuda")
        m32 = cfg_32["models"][0]
        self.assertEqual(m32["family"], "fish_drama3")
        self.assertEqual(m32["task"], "clon")
        self.assertEqual(m32["session_options"]["moe_cpu_expert_layers"], 0)
        self.assertEqual(m32["session_options"]["fish_drama3.context_length"], 4096)
        self.assertEqual(m32["session_options"]["fish_drama3.perf_mode"], "cuda_perf")
        self.assertEqual(m32["default_request_options"]["top_k"], 4097)

        cfg_24 = json.loads((DEPLOY_DIR / "configs" / "drama3_audiocpp_24gb.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_24["backend"], "cuda")
        m24 = cfg_24["models"][0]
        self.assertEqual(m24["family"], "fish_drama3")
        self.assertEqual(m24["session_options"]["moe_cpu_expert_layers"], 5)
        self.assertEqual(m24["session_options"]["fish_drama3.context_length"], 2048)
        self.assertEqual(m24["session_options"]["fish_drama3.perf_mode"], "cuda_perf")
        self.assertEqual(m24["default_request_options"]["top_k"], 4097)

    def test_audiocpp_for_vram_gb_auto_sizing_and_command(self) -> None:
        model = "/models/jmica_gguf/drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf"

        eng_32 = AudioCppDrama3Engine.for_vram_gb(32.0, model_path=model, port=8012, voice_dir=Path("/tmp/voices"))
        scfg_32 = eng_32.build_server_config()
        self.assertEqual(scfg_32["voice_dir"], "/tmp/voices")
        self.assertEqual(scfg_32["models"][0]["id"], "fishaudio/drama-3")
        self.assertEqual(scfg_32["models"][0]["session_options"]["moe_cpu_expert_layers"], 0)
        self.assertEqual(scfg_32["models"][0]["session_options"]["fish_drama3.context_length"], 4096)

        eng_24 = AudioCppDrama3Engine.for_vram_gb(24.0, model_path=model, port=8012)
        scfg_24 = eng_24.build_server_config()
        self.assertEqual(scfg_24["models"][0]["session_options"]["moe_cpu_expert_layers"], 5)
        self.assertEqual(scfg_24["models"][0]["session_options"]["fish_drama3.context_length"], 2048)

        cmd = eng_32.build_command(Path("/tmp/srv.json"), Path("/tmp/srv.log"))
        self.assertEqual(cmd[1:], ["--config", "/tmp/srv.json", "--log", "--log-file", "/tmp/srv.log"])

    def test_tbdub_fast_engine_mode_parsing(self) -> None:
        parse_mode = _load_parse_engine_mode()
        self.assertEqual(
            parse_mode("fast_int8_sage2pp_autotune_compile"),
            {
                "quant_mode": "int8",
                "attn_backend": "sage2pp",
                "use_compile": True,
                "compile_mode": "max-autotune-no-cudagraphs",
            },
        )
        self.assertEqual(
            parse_mode("fast_int8_sage2pp_compile"),
            {"quant_mode": "int8", "attn_backend": "sage2pp", "use_compile": True, "compile_mode": "default"},
        )
        self.assertEqual(
            parse_mode("bf16"),
            {"quant_mode": "bf16", "attn_backend": "sdpa", "use_compile": False, "compile_mode": "default"},
        )


if __name__ == "__main__":
    unittest.main()
