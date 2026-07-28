import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import OCR_MAX_IMAGE_BYTES
from app.pipeline import OCRPipeline

ALLOWED_CONTENT_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}

app = FastAPI(
    title="Iranian Bank Receipt OCR",
    version="0.1.0",
    description="Local-first OCR and structured field extraction for Iranian bank receipts.",
)


@lru_cache(maxsize=1)
def get_pipeline() -> OCRPipeline:
    return OCRPipeline()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    try:
        get_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"OCR model is not ready: {exc}") from exc
    return {"status": "ready"}


def _save_upload(file: UploadFile, destination: Path) -> None:
    bytes_written = 0
    with destination.open("wb") as output:
        while chunk := file.file.read(1024 * 1024):
            bytes_written += len(chunk)
            if bytes_written > OCR_MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Image is too large.")
            output.write(chunk)


@app.post("/v1/receipts/ocr")
def ocr_receipt(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported image type.")

    request_id = str(uuid.uuid4())
    suffix = ALLOWED_CONTENT_TYPES[file.content_type]
    temporary_path: Path | None = None
    started = time.perf_counter()

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        _save_upload(file, temporary_path)

        result = get_pipeline().process_receipt(str(temporary_path))
        return {
            "request_id": request_id,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "result": result,
        }
    except HTTPException:
        raise
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {exc}") from exc
    finally:
        file.file.close()
        if temporary_path:
            temporary_path.unlink(missing_ok=True)
