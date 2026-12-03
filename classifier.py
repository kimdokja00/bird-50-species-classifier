"""Local inference module and CLI for the EfficientNet-B2 bird species classifier."""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "bird-species-50-model"


class ClassifierError(Exception):
    """Base error for bird species classification failures."""


class InvalidImageError(ClassifierError):
    """Raised when input bytes or files cannot be decoded as an image."""


@dataclass(frozen=True)
class Prediction:
    """Single ranked species prediction."""

    class_id: int
    label: str
    formatted_label: str
    confidence: float


@dataclass(frozen=True)
class ClassificationResult:
    """Complete classification response for an input image."""

    predictions: list[Prediction]
    inference_ms: float
    image_size: tuple[int, int]
    device: str
    model_dir: str

    def to_dict(self) -> dict[str, object]:
        """Serialize the result into a JSON-compatible dictionary."""
        return {
            "predictions": [asdict(item) for item in self.predictions],
            "inference_ms": round(self.inference_ms, 2),
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "device": self.device,
            "model_dir": self.model_dir,
        }


def format_species_name(raw_label: str) -> str:
    """Convert uppercase dataset labels into readable title case without apostrophe glitches."""
    return " ".join(word.capitalize() for word in raw_label.strip().split())


def _resolve_label(id2label: dict[object, str], class_id: int) -> str:
    """Look up a species name across int or string id2label keys."""
    if class_id in id2label:
        return str(id2label[class_id])
    str_key = str(class_id)
    if str_key in id2label:
        return str(id2label[str_key])
    return f"CLASS_{class_id}"


class BirdClassifier:
    """Loads the local Hugging Face bird-species-classifier model and runs inference."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, device: str | None = None) -> None:
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        chosen_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(chosen_device)

        self._processor = AutoImageProcessor.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        self._model.to(self.device)
        self._model.eval()
        self._infer_lock = threading.Lock()

        self._id2label: dict[object, str] = dict(self._model.config.id2label)
        self.num_species = int(self._model.config.num_labels)

    def list_species(self) -> list[str]:
        """Return all supported species labels sorted alphabetically."""
        return sorted(str(label) for label in self._id2label.values())

    def classify_image(self, image: Image.Image, top_k: int = 5) -> ClassificationResult:
        """Classify a PIL image and return top-k predictions."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = rgb_image.size
        k = min(top_k, self.num_species)

        inputs = self._processor(images=rgb_image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        start = time.perf_counter()
        with self._infer_lock, torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
            top_probs, top_indices = torch.topk(probabilities, k=k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        predictions: list[Prediction] = []
        for prob_tensor, idx_tensor in zip(top_probs, top_indices):
            class_id = int(idx_tensor.item())
            raw_label = _resolve_label(self._id2label, class_id)
            predictions.append(
                Prediction(
                    class_id=class_id,
                    label=raw_label,
                    formatted_label=format_species_name(raw_label),
                    confidence=float(prob_tensor.item()),
                )
            )

        return ClassificationResult(
            predictions=predictions,
            inference_ms=elapsed_ms,
            image_size=(width, height),
            device=self.device.type,
            model_dir=str(self.model_dir),
        )

    def classify_bytes(self, data: bytes, top_k: int = 5) -> ClassificationResult:
        """Decode raw image bytes and run classification."""
        if not data:
            raise InvalidImageError("Image payload is empty.")
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return self.classify_image(image, top_k=top_k)
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Could not decode uploaded file as a valid image.") from exc

    def classify_path(self, image_path: Path | str, top_k: int = 5) -> ClassificationResult:
        """Open an image file from disk and run classification."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as image:
                image.load()
                return self.classify_image(image, top_k=top_k)
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError(f"Could not decode image file: {path}") from exc


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify bird species from local image files using the cloned EfficientNet-B2 model."
    )
    parser.add_argument(
        "images",
        nargs="*",
        help="One or more paths to bird images (JPG, PNG, WEBP, etc.).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predictions to display (default: 5).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to local model directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON.",
    )
    parser.add_argument(
        "--list-species",
        action="store_true",
        help="List all supported bird species and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for classifying local images."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.list_species and not args.images:
        parser.print_help()
        return 2

    classifier = BirdClassifier(model_dir=args.model_dir)

    if args.list_species:
        species = classifier.list_species()
        if args.json:
            print(json.dumps({"count": len(species), "species": species}, indent=2))
        else:
            for idx, name in enumerate(species, start=1):
                print(f"{idx:>3}. {format_species_name(name)}")
        return 0

    results_payload: list[dict[str, object]] = []
    exit_code = 0

    for raw_path in args.images:
        path = Path(raw_path)
        try:
            result = classifier.classify_path(path, top_k=args.top_k)
        except (FileNotFoundError, InvalidImageError, ValueError) as exc:
            exit_code = 1
            if args.json:
                results_payload.append({"file": str(path), "error": str(exc)})
            else:
                print(f"Error [{path}]: {exc}", file=sys.stderr)
            continue

        if args.json:
            payload = result.to_dict()
            payload["file"] = str(path)
            results_payload.append(payload)
        else:
            width, height = result.image_size
            print(f"\nImage: {path} ({width}x{height}) | {result.inference_ms:.1f} ms on {result.device}")
            for rank, pred in enumerate(result.predictions, start=1):
                pct = pred.confidence * 100.0
                print(f"  {rank}. {pred.formatted_label:<32} {pct:6.2f}%  ({pred.label})")

    if args.json:
        print(json.dumps(results_payload if len(results_payload) > 1 else results_payload[0], indent=2))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
