"""Serve the MedQA interface and expose the saved classifier locally."""

from __future__ import annotations

import json
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import joblib


ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
MODEL_PATH = ROOT / "models" / "medical_qa_pipeline.joblib"
MODEL = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class MedQAHandler(SimpleHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 - required by the stdlib server API
        if self.path != "/api/predict":
            self.send_error(404, "Endpoint not found")
            return

        if MODEL is None:
            self._json_response({"error": "Model not found. Run `python main.py` first."}, 503)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            question = str(payload.get("question", "")).strip()
            if not question:
                raise ValueError("Question cannot be empty")
            if len(question) > 2000:
                raise ValueError("Question must be 2,000 characters or fewer")

            decision = str(MODEL.predict([question])[0])
            probabilities = MODEL.predict_proba([question])[0]
            confidence = float(max(probabilities))
            self._json_response({"decision": decision, "confidence": round(confidence, 3)})
        except (ValueError, json.JSONDecodeError, TypeError) as exc:
            self._json_response({"error": str(exc)}, 400)

    def _json_response(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    handler = partial(MedQAHandler, directory=str(WEB_DIR))
    server = HTTPServer(("127.0.0.1", 8000), handler)
    print("MedQA is running at http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MedQA")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
