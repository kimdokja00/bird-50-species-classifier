"""Tests for the local Bird Species Classifier CLI and web server."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from app import BirdClassifierServer, UnsupportedUploadError, extract_upload_bytes
from classifier import BirdClassifier, InvalidImageError, format_species_name, main as cli_main


def _make_png_bytes(mode: str = "RGB", size: tuple[int, int] = (280, 220)) -> bytes:
    color = (65, 110, 85, 200) if mode == "RGBA" else (65, 110, 85) if mode == "RGB" else 128
    image = Image.new(mode, size, color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class BirdClassifierTests(unittest.TestCase):
    """Verifies model loading, image preprocessing, CLI, and HTTP endpoints."""

    classifier: BirdClassifier

    @classmethod
    def setUpClass(cls) -> None:
        cls.classifier = BirdClassifier()

    def test_loads_all_50_species(self) -> None:
        self.assertEqual(self.classifier.num_species, 50)
        species = self.classifier.list_species()
        self.assertEqual(len(species), 50)
        self.assertIn("AFRICAN CROWNED CRANE", species)
        self.assertIn("BALD EAGLE", species)
        self.assertIn("PEACOCK", species)
        self.assertIn("WOOD DUCK", species)

    def test_extract_upload_bytes(self) -> None:
        png_bytes = _make_png_bytes()
        boundary = "----BirdBoundary"
        multipart_body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="bird.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        extracted = extract_upload_bytes(f"multipart/form-data; boundary={boundary}", multipart_body)
        self.assertEqual(extracted, png_bytes)
        self.assertEqual(extract_upload_bytes("image/png", png_bytes), png_bytes)
        with self.assertRaises(UnsupportedUploadError):
            extract_upload_bytes("text/plain", b"hello")

    def test_format_species_name(self) -> None:
        self.assertEqual(format_species_name("ABBOTTS BABBLER"), "Abbotts Babbler")
        self.assertEqual(format_species_name("COCK OF THE  ROCK"), "Cock Of The Rock")

    def test_classify_rgb_rgba_and_grayscale_images(self) -> None:
        for mode in ("RGB", "RGBA", "L"):
            result = self.classifier.classify_bytes(_make_png_bytes(mode=mode), top_k=5)
            self.assertEqual(len(result.predictions), 5)
            self.assertEqual(result.image_size, (280, 220))
            confidences = [pred.confidence for pred in result.predictions]
            self.assertEqual(confidences, sorted(confidences, reverse=True))
            self.assertTrue(all(0.0 <= c <= 1.0 for c in confidences))
            self.assertLessEqual(sum(confidences), 1.0001)

    def test_invalid_bytes_raise_invalid_image_error(self) -> None:
        with self.assertRaises(InvalidImageError):
            self.classifier.classify_bytes(b"not-an-image")

    def test_cli_json_output_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "sample.png"
            image_path.write_bytes(_make_png_bytes())

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = cli_main([str(image_path), "--top-k", "3", "--json"])

            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(len(payload["predictions"]), 3)
            self.assertEqual(payload["file"], str(image_path))

        missing_code = cli_main(["does-not-exist.jpg"])
        self.assertEqual(missing_code, 1)

    def test_http_endpoints(self) -> None:
        server = BirdClassifierServer(("127.0.0.1", 0), classifier=self.classifier)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"

        try:
            with urllib.request.urlopen(f"{base_url}/api/health") as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["num_species"], 50)

            with urllib.request.urlopen(f"{base_url}/api/species?q=kingfisher") as resp:
                self.assertEqual(resp.status, 200)
                species_data = json.loads(resp.read().decode("utf-8"))
                self.assertGreater(species_data["count"], 0)

            with urllib.request.urlopen(f"{base_url}/") as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("Bird Species Classifier", html)

            # Multipart upload
            boundary = "----BirdTestBoundary123"
            png_bytes = _make_png_bytes()
            multipart_body = (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="file"; filename="bird.png"\r\n'
                "Content-Type: image/png\r\n\r\n"
            ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

            req = urllib.request.Request(
                f"{base_url}/api/classify?top_k=4",
                data=multipart_body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                self.assertEqual(resp.status, 200)
                result = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(result["predictions"]), 4)

            # Invalid upload returns HTTP 400
            bad_req = urllib.request.Request(
                f"{base_url}/api/classify",
                data=b"invalid-image-bytes",
                headers={"Content-Type": "image/png"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req)
            try:
                self.assertEqual(ctx.exception.code, 400)
            finally:
                ctx.exception.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
