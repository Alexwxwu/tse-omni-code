"""Smoke tests: no GPU and no dataset needed (torch/funcodec must be installed).

Run:  PYTHONPATH=src python -m unittest discover -s tests -v
"""
import importlib
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
sys.path.insert(0, str(SRC))


class TestRegistry(unittest.TestCase):
    def test_entries_import(self):
        from model_registry import MODEL_REGISTRY

        self.assertIn("laura_tse", MODEL_REGISTRY)
        for name, (module_path, class_name) in MODEL_REGISTRY.items():
            module = importlib.import_module(module_path)
            self.assertTrue(hasattr(module, class_name), f"{module_path}.{class_name}")

    def test_unknown_name_fails(self):
        from model_registry import resolve_model_name

        class Args:
            model_name = "does_not_exist"

        with self.assertRaises(ValueError):
            resolve_model_name(Args(), laura=True)


class TestConfig(unittest.TestCase):
    def test_model_config(self):
        path = REPO_ROOT / "configs" / "model" / "laura_tse.yaml"
        cfg = yaml.safe_load(path.read_text())
        for key in ("text_encoder", "codec_encoder", "model_conf", "input_size"):
            self.assertIn(key, cfg)
        self.assertEqual(cfg["model_conf"]["predict_nq"], 2)
        self.assertEqual(cfg["model_conf"]["codec_conf"]["num_quantizers"], 32)


class TestDataload(unittest.TestCase):
    def test_import_and_dispatch_table(self):
        import data.dataload as dl

        self.assertTrue(hasattr(dl, "get_dataloader"))
        source = Path(dl.__file__).read_text()
        for mode in ("normal", "vocc_vox2", "vocc_lrs3", "scale", "scale_trimodal",
                     "gesture", "gesture_trimodal", "switch", "switch_sws_token"):
            self.assertIn(f'"{mode}"', source)


class TestScp(unittest.TestCase):
    def test_scp_utils(self):
        sys.path.insert(0, str(REPO_ROOT / "dataprep"))
        from scp_utils import scp_line

        self.assertEqual(scp_line("a", "/tmp/a.wav"), "a /tmp/a.wav")

    def test_shipped_lists(self):
        candidates = list((REPO_ROOT / "data" / "dump" / "wavs").glob("*/*.scp"))
        if not candidates:
            self.skipTest("data/ lists not present in this checkout")
        first_line = candidates[0].read_text().splitlines()[0]
        self.assertTrue(first_line.split(" ")[0])


class TestShippedLists(unittest.TestCase):
    """mix / s1 / aux lists of a shipped split must share the same ids."""

    def test_ids_aligned(self):
        base = REPO_ROOT / "data" / "dump" / "wavs" / "vox2_en_2spk_test_list-scale"
        files = [base / "mix_clean.scp", base / "s1.scp", base / "aux_s1.scp"]
        if not all(f.is_file() for f in files):
            self.skipTest("shipped vox2 test lists not present")
        ids = []
        for f in files:
            ids.append([line.split(" ")[0] for line in f.read_text().splitlines()[:100] if line])
        self.assertTrue(ids[0])
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[0], ids[2])


class TestScripts(unittest.TestCase):
    def test_bash_syntax(self):
        for script in (REPO_ROOT / "scripts").rglob("*.sh"):
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"{script}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
