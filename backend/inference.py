from hashlib import sha256
from io import BytesIO
import json
from time import perf_counter

import cv2
from fastapi import HTTPException
import joblib
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from typing import Literal

from pathlib import Path
from threading import BoundedSemaphore

ART = Path(__file__).resolve().parents[1] / "ml" / "artifacts"
INFERENCE_SLOTS = BoundedSemaphore(1)
cv2.setNumThreads(1)

LIMIT = 5 * 1024 * 1024
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}


class Prediction(BaseModel):
    predicted_class: Literal["Crack", "No crack"]
    crack_probability: float = Field(ge=0, le=1)
    non_crack_probability: float = Field(ge=0, le=1)
    inference_ms: float = Field(ge=0)
    model_version: str


def decode(data, mime):
    if len(data) > LIMIT:
        raise HTTPException(413, "Choose an image of 5 MB or less.")
    if mime not in FORMATS:
        raise HTTPException(415, "Use a JPEG or PNG image.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
            if image.format != FORMATS[mime]:
                raise HTTPException(
                    415, "Image content does not match the declared file type."
                )
            if image.width * image.height > 16_000_000 or getattr(
                image, "is_animated", False
            ):
                raise HTTPException(422, "Use a still image up to 16 megapixels.")
            image.verify()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError()
        return bgr
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error):
        raise HTTPException(
            422, "Unreadable image. Choose a valid JPEG or PNG."
        ) from None


class Model:
    def __init__(self):
        self.info = json.loads((ART / "model_info.json").read_text(encoding="utf8"))
        self.metrics = json.loads((ART / "metrics.json").read_text())
        path = ART / "model.joblib"
        if sha256(path.read_bytes()).hexdigest() != self.metrics["model_sha256"]:
            raise ValueError("Evaluation and model do not match")
        self.pipeline = joblib.load(path)

    def predict(self, image):
        start = perf_counter()
        no, yes = self.pipeline.predict_proba([image])[0]
        return Prediction(
            predicted_class="Crack" if yes >= self.info["threshold"] else "No crack",
            crack_probability=yes,
            non_crack_probability=no,
            inference_ms=round((perf_counter() - start) * 1000, 3),
            model_version=self.info["version"],
        )

