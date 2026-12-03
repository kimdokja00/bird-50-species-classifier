"""Local HTTP server and web UI for the Bird Species Classifier."""

from __future__ import annotations

import argparse
import json
import mimetypes
import webbrowser
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence
from urllib.parse import parse_qs, urlparse

from classifier import DEFAULT_MODEL_DIR, BirdClassifier, InvalidImageError, format_species_name

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MiB
DEFAULT_TOP_K = 5
MAX_TOP_K = 20


class PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body exceeds MAX_UPLOAD_BYTES."""


class UnsupportedUploadError(ValueError):
    """Raised when an upload request lacks a valid image payload."""


def parse_multipart_image(content_type: str, body: bytes) -> bytes:
    """Extract the first uploaded file field from a multipart/form-data request."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    if not message.is_multipart():
        raise UnsupportedUploadError("Malformed multipart/form-data payload.")

    for part in message.iter_parts():
        filename = part.get_filename()
        part_name = part.get_param("name", header="content-disposition")
        if filename is not None or part_name in {"file", "image"}:
            payload = part.get_payload(decode=True)
            if payload:
                return payload
    raise UnsupportedUploadError("No image file found in multipart upload.")


def extract_upload_bytes(content_type: str, body: bytes) -> bytes:
    """Extract raw image bytes from multipart/form-data or direct binary requests."""
    lowered = content_type.lower().split(";", 1)[0].strip()
    if lowered == "multipart/form-data":
        return parse_multipart_image(content_type, body)
    if lowered.startswith("image/") or lowered in {"application/octet-stream", ""}:
        if not body:
            raise UnsupportedUploadError("Request body is empty.")
        return body
    raise UnsupportedUploadError(f"Unsupported Content-Type: {lowered}")


def _parse_top_k(raw_value: str | None) -> int:
    if raw_value is None:
        return DEFAULT_TOP_K
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise ValueError("top_k must be an integer.") from exc
    return max(1, min(parsed, MAX_TOP_K))


class BirdClassifierServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying shared classifier state."""

    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        classifier: BirdClassifier,
        web_dir: Path = WEB_DIR,
    ) -> None:
        self.classifier = classifier
        self.web_dir = web_dir.resolve()
        self._species_cache = [
            {"raw": label, "formatted": format_species_name(label)}
            for label in classifier.list_species()
        ]
        super().__init__(server_address, BirdRequestHandler)


class BirdRequestHandler(BaseHTTPRequestHandler):
    """Serves the static web UI and JSON classification API."""

    server: BirdClassifierServer

    def log_message(self, format: str, *args: object) -> None:
        # Keep console output concise and readable.
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_static_file(self, relative_path: str) -> None:
        target = (self.server.web_dir / relative_path.lstrip("/")).resolve()
        try:
            target.relative_to(self.server.web_dir)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied."})
            return

        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Resource not found."})
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content_type = mime_type or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript",
            "application/json",
        }:
            content_type = f"{content_type}; charset=utf-8"

        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise UnsupportedUploadError("Content-Length header is required.")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise UnsupportedUploadError("Invalid Content-Length header.") from exc

        if length <= 0:
            raise UnsupportedUploadError("Request body is empty.")
        if length > MAX_UPLOAD_BYTES:
            raise PayloadTooLargeError(
                f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB upload limit."
            )
        return self.rfile.read(length)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_static_file("index.html")
            return

        if parsed.path == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "num_species": self.server.classifier.num_species,
                    "device": self.server.classifier.device.type,
                },
            )
            return

        if parsed.path == "/api/species":
            query = parse_qs(parsed.query)
            search = query.get("q", [""])[0].strip().lower()
            items = self.server._species_cache
            if search:
                items = [
                    item
                    for item in items
                    if search in item["raw"].lower() or search in item["formatted"].lower()
                ]
            self._send_json(
                HTTPStatus.OK,
                {
                    "total": self.server.classifier.num_species,
                    "count": len(items),
                    "species": items,
                },
            )
            return

        self._send_static_file(parsed.path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/classify":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
            return

        try:
            query = parse_qs(parsed.query)
            top_k = _parse_top_k(query.get("top_k", [None])[0])
            body = self._read_body()
            content_type = self.headers.get("Content-Type", "application/octet-stream")
            image_bytes = extract_upload_bytes(content_type, body)
            result = self.server.classifier.classify_bytes(image_bytes, top_k=top_k)
        except PayloadTooLargeError as exc:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
            return
        except (UnsupportedUploadError, InvalidImageError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Inference failed: {exc}"})
            return

        self._send_json(HTTPStatus.OK, result.to_dict())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local Bird Species Classifier web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Path to local model directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the web UI in your default browser.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Start the local Bird Species Classifier HTTP server."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    classifier = BirdClassifier(model_dir=args.model_dir)
    server = BirdClassifierServer((args.host, args.port), classifier=classifier)
    url = f"http://{args.host}:{server.server_port}"

    print(
        f"Bird Species Classifier running at {url} "
        f"({classifier.num_species} species, device={classifier.device.type})",
        flush=True,
    )
    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
