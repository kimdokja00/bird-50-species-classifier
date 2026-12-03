"""Tests validating bird_species_50_colab.ipynb structure, syntax, and helpers."""

from __future__ import annotations

import ast
import inspect
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification, TrainingArguments

NOTEBOOK_PATH = Path(__file__).resolve().parent / "bird_species_50_colab.ipynb"
MODEL_DIR = Path(__file__).resolve().parent / "bird-species-50-model"
FULL_DATASET_LABELS = Path(__file__).resolve().parent.parent / "bird-species-dataset" / "birds_labels.txt"


def _strip_ipython_lines(source: str) -> str:
    kept = [
        line
        for line in source.splitlines()
        if not line.lstrip().startswith(("!", "%"))
    ]
    return "\n".join(kept)


def _load_cell_namespace(cell_ids: list[str]) -> dict[str, object]:
    import random
    from transformers import set_seed

    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells_by_id = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}

    namespace: dict[str, object] = {
        "random": random,
        "np": np,
        "torch": torch,
        "set_seed": set_seed,
    }
    for cell_id in cell_ids:
        code = _strip_ipython_lines(cells_by_id[cell_id])
        exec(compile(code, f"<cell:{cell_id}>", "exec"), namespace)
    return namespace


def _add_tar_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


class ColabNotebookTests(unittest.TestCase):
    """Validates notebook structure, syntax, tar loader, species list, and core helpers."""

    def test_notebook_json_and_all_code_cells_parse(self) -> None:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertGreaterEqual(len(notebook["cells"]), 10)

        code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 9)
        for cell in code_cells:
            source = _strip_ipython_lines("".join(cell["source"]))
            ast.parse(source, filename=f"<cell:{cell['id']}>")

    def test_curated_50_species_all_exist_in_dataset_config(self) -> None:
        if FULL_DATASET_LABELS.is_file():
            all_labels = sorted(
                line.strip()
                for line in FULL_DATASET_LABELS.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        else:
            config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
            all_labels = sorted(set(config["id2label"].values()))

        ns = _load_cell_namespace(["config-species"])
        curated = ns["CURATED_50_SPECIES"]
        self.assertEqual(len(curated), 50)
        self.assertEqual(len(set(curated)), 50)
        missing = [name for name in curated if name not in all_labels]
        self.assertEqual(missing, [])

        select_fn = ns["select_target_species"]
        self.assertEqual(len(select_fn(all_labels, mode="curated_50", num_classes=50)), 50)
        self.assertEqual(len(select_fn(all_labels, mode="first_50", num_classes=50)), 50)
        self.assertEqual(len(select_fn(all_labels, mode="random_50", num_classes=50, seed=42)), 50)

    def test_tar_extraction_dataset_and_trainer_helpers(self) -> None:
        notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cells_by_id = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}

        ns: dict[str, object] = {}
        setup_code = "\n".join(
            [
                "import inspect, os, random, shutil, tarfile",
                "from pathlib import Path",
                "import numpy as np",
                "import torch",
                "from PIL import Image, ImageOps",
                "from sklearn.metrics import precision_recall_fscore_support",
                "from torch.utils.data import Dataset",
                "from transformers import AutoImageProcessor, Trainer, TrainingArguments, set_seed",
                "BASE_MODEL = str(Path(r'" + str(MODEL_DIR) + "'))",
                "IMAGE_SIZE = 260",
                "WEIGHT_DECAY = 0.01",
                "SEED = 42",
            ]
        )
        exec(setup_code, ns)

        # Load extract_selected_from_tar from Cell 4
        cell4_tree = ast.parse(cells_by_id["load-filter-dataset"])
        cell4_defs = [
            node
            for node in cell4_tree.body
            if isinstance(node, (ast.FunctionDef, ast.Assign))
            and (isinstance(node, ast.FunctionDef) or (len(node.targets) == 1 and getattr(node.targets[0], "id", "") == "ALLOWED_IMAGE_EXTS"))
        ]
        exec(compile(ast.Module(body=cell4_defs, type_ignores=[]), "<cell4>", "exec"), ns)

        # Create sample tar.gz with 2 target classes, 1 ignored class, and 1 non-image file
        img_buf = io.BytesIO()
        Image.new("RGB", (64, 64), (10, 90, 40)).save(img_buf, format="JPEG")
        jpg_bytes = img_buf.getvalue()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            tar_path = tmp_path / "sample.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tar:
                _add_tar_bytes(tar, "train/BALD EAGLE/001.jpg", jpg_bytes)
                _add_tar_bytes(tar, "train/BARN OWL/002.jpg", jpg_bytes)
                _add_tar_bytes(tar, "train/IGNORED BIRD/003.jpg", jpg_bytes)
                _add_tar_bytes(tar, "train/BALD EAGLE/readme.txt", b"ignore")

            extracted = ns["extract_selected_from_tar"](
                tar_path,
                tmp_path / "extracted",
                {"BALD EAGLE": 0, "BARN OWL": 1},
            )
            self.assertEqual(len(extracted), 2)
            self.assertEqual([lbl for _, lbl in extracted], [0, 1])

            # Load Cell 5 classes/helpers without pre-populating split_samples
            cell5_lines = [
                line
                for line in cells_by_id["preprocessing-and-trainer-helpers"].splitlines()
                if "split_samples[" not in line and "Datasets ready:" not in line
            ]
            exec("\n".join(cell5_lines), ns)

            ds = ns["BirdTarDataset"](extracted, ns["processor"], augment=True)
            self.assertEqual(len(ds), 2)
            batch = ns["collate_fn"]([ds[0], ds[1]])
            self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 260, 260))
            self.assertEqual(batch["labels"].tolist(), [0, 1])

            ns["train_ds"] = ds
            real_sig = inspect.signature(TrainingArguments.__init__)
            with mock.patch.dict(ns, {"TrainingArguments": lambda **kw: kw}):
                with mock.patch("inspect.signature", return_value=real_sig):
                    captured_kwargs = ns["make_training_args"](
                        tmp_path / "nb_test",
                        epochs=2,
                        lr=5e-5,
                        batch_size=16,
                    )
            for key in captured_kwargs:
                self.assertIn(key, real_sig.parameters)
            self.assertEqual(captured_kwargs["num_train_epochs"], 2)
            self.assertFalse(captured_kwargs["remove_unused_columns"])

            # Metrics check
            logits = np.array(
                [
                    [10.0, 1.0, 0.0, -1.0, -2.0, -3.0],
                    [0.0, 10.0, 1.0, -1.0, -2.0, -3.0],
                    [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                ]
            )
            labels = np.array([0, 1, 3])
            metrics = ns["compute_classification_metrics"]((logits, labels))
            self.assertAlmostEqual(metrics["accuracy"], 2 / 3, places=4)
            self.assertAlmostEqual(metrics["top5_accuracy"], 1.0, places=4)

            # Cell 8 pure functions
            cell8_tree = ast.parse(cells_by_id["ieee-eval-and-plots"])
            cell8_fns = [node for node in cell8_tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=cell8_fns, type_ignores=[]), "<cell8>", "exec"), ns)
            cm = np.array([[5, 2, 0], [1, 4, 0], [0, 3, 6]])
            pairs = ns["extract_top_confused_pairs"](cm, ["A", "B", "C"], top_n=2)
            self.assertEqual(pairs[0], {"true_species": "C", "predicted_species": "B", "errors": 3})

            # Cell 9 ONNX export check
            cell9_tree = ast.parse(cells_by_id["onnx-export-and-benchmark"])
            cell9_fns = [node for node in cell9_tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=cell9_fns, type_ignores=[]), "<cell9>", "exec"), ns)

            model = AutoModelForImageClassification.from_pretrained(str(MODEL_DIR), local_files_only=True)
            onnx_out = tmp_path / "test.onnx"
            ns["export_model_to_onnx"](model, onnx_out, image_size=260)
            self.assertTrue(onnx_out.is_file())
            self.assertGreater(onnx_out.stat().st_size, 1_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
