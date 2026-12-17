"""Unit tests for RTX 5090 (32 GB, Blackwell sm_120) quantization & engine configurations."""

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

from drama3_engine import AudioCppDrama3Engine, VLLMOmniDrama3Engine


def _load_parse_engine_mode():
    src = (DEPLOY_DIR / "modal_worker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_engine_mode":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "modal_worker.py", "exec"), {"Any": object}, ns)
            return ns["_parse_engine_mode"]
    raise AssertionError("_parse_engine_mode not found in deploy/modal_worker.py")


class TestRTX5090EngineConfigs(unittest.TestCase):
    def test_drama3_32gb_deploy_yaml_exists_and_has_required_knobs(self) -> None:
        cfg_path = DEPLOY_DIR / "configs" / "drama3_vllm_rtx5090_32gb.yaml"
        self.assertTrue(cfg_path.exists(), f"Missing {cfg_path}")
        txt = cfg_path.read_text(encoding="utf-8")
        for needle in (
            "moe_backend: marlin",
            "gpu_memory_utilization: 0.87",
            "gpu_memory_utilization: 0.05",
            "max_num_seqs: 12",
            "max_cudagraph_capture_size: 12",
            "fish_speech_dac_cuda_graphs: false",
            "cuda_mps: false",
        ):
            self.assertIn(needle, txt)

    def test_vllm_omni_drama3_engine_32gb_command(self) -> None:
        cfg_path = DEPLOY_DIR / "configs" / "drama3_vllm_rtx5090_32gb.yaml"
        eng = VLLMOmniDrama3Engine(
            model_ref="/models_llm/drama-3-nvfp4",
            vllm_bin="/opt/venvs/drama3/bin/vllm",
            port=8012,
            served_model_name="fishaudio/drama-3",
            deploy_config_path=cfg_path,
        )
        cmd = eng.build_command()
        self.assertEqual(cmd[:4], ["/opt/venvs/drama3/bin/vllm", "serve", "/models_llm/drama-3-nvfp4", "--omni"])
        self.assertIn("--served-model-name", cmd)
        self.assertIn("fishaudio/drama-3", cmd)
        self.assertIn("--deploy-config", cmd)
        self.assertIn(str(cfg_path), cmd)
        self.assertEqual(eng.api_model_name, "fishaudio/drama-3")

    def test_vllm_omni_drama3_engine_legacy_96gb_command(self) -> None:
        eng = VLLMOmniDrama3Engine(model_ref="fishaudio/drama-3", vllm_bin="vllm", port=8012)
        cmd = eng.build_command()
        self.assertEqual(cmd, ["vllm", "serve", "fishaudio/drama-3", "--omni", "--host", "127.0.0.1", "--port", "8012"])
        self.assertEqual(eng.api_model_name, "fishaudio/drama-3")

    def test_audiocpp_drama3_32gb_config_and_engine(self) -> None:
        cfg_path = DEPLOY_DIR / "configs" / "drama3_audiocpp_rtx5090_32gb.json"
        self.assertTrue(cfg_path.exists(), f"Missing {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["backend"], "cuda")
        m0 = raw["models"][0]
        self.assertEqual(m0["family"], "fish_drama3")
        self.assertEqual(m0["task"], "clon")
        self.assertEqual(m0["session_options"]["moe_cpu_expert_layers"], 0)
        self.assertEqual(m0["session_options"]["fish_drama3.perf_mode"], "cuda_perf")
        self.assertEqual(m0["default_request_options"]["top_k"], 4097)

        eng = AudioCppDrama3Engine(
            model_path="/models/jmica_gguf/drama-3-backbone-8bit-F32-routers-BF16-embed-head-experts-Q4_K_S.gguf",
            port=8012,
            voice_dir=Path("/tmp/voices"),
        )
        scfg = eng.build_server_config()
        self.assertEqual(scfg["voice_dir"], "/tmp/voices")
        self.assertEqual(scfg["models"][0]["id"], "fishaudio/drama-3")
        cmd = eng.build_command(Path("/tmp/srv.json"), Path("/tmp/srv.log"))
        self.assertEqual(cmd[1:], ["--config", "/tmp/srv.json", "--log", "--log-file", "/tmp/srv.log"])

    def test_tbdub_blackwell_engine_mode_parsing(self) -> None:
        parse_mode = _load_parse_engine_mode()
        self.assertEqual(
            parse_mode("fast_int8_sage2pp_compile"),
            {"quant_mode": "int8", "attn_backend": "sage2pp", "use_compile": True, "compile_mode": "default"},
        )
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
            parse_mode("fast_nvfp4_mixed_int8_sage2pp_compile"),
            {
                "quant_mode": "nvfp4_mixed_int8",
                "attn_backend": "sage2pp",
                "use_compile": True,
                "compile_mode": "default",
            },
        )
        self.assertEqual(
            parse_mode("fast_nvfp4_sage2pp_compile"),
            {"quant_mode": "nvfp4", "attn_backend": "sage2pp", "use_compile": True, "compile_mode": "default"},
        )
        self.assertEqual(
            parse_mode("fast_fp8_sage_compile"),
            {"quant_mode": "fp8", "attn_backend": "sage1", "use_compile": True, "compile_mode": "default"},
        )


if __name__ == "__main__":
    unittest.main()
