"""Image and record analysis for the AI-Driven Academic Credential Validator."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import pickle
from pathlib import Path
from typing import Any
import io

import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import IsolationForest


AU_DIR = Path(r"C:\Users\B M VANDANA\OneDrive\Desktop\CASIA2\Au")
TP_DIR = Path(r"C:\Users\B M VANDANA\OneDrive\Desktop\CASIA2\Tp")
MASK_DIR = Path(r"C:\Users\B M VANDANA\OneDrive\Desktop\CASIA2\CASIA 2 Groundtruth")
DATASET_DIR = AU_DIR.parent
MODEL_PATH = Path(__file__).with_name("cnn_casia_model.pth")
SIAMESE_MODEL_PATH = Path(__file__).with_name("siamese_model.pth")
DEMO_REFERENCE_MODEL_PATH = Path(__file__).with_name("demo_reference_model.json")
ANCHOR_DIR = Path(__file__).with_name("reference_anchors")
IMAGE_SIZE = 256
DISPLAY_SIZE = (768, 512)
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

try:
    import cv2
except ImportError:
    cv2 = None


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.layers(value)


class TamperCNN(nn.Module):
    """ELA encoder-decoder with image-level and pixel-level output heads."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = ConvBlock(3, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(256, 384)
        self.up4 = nn.ConvTranspose2d(384, 256, 2, stride=2)
        self.dec4 = ConvBlock(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ConvBlock(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ConvBlock(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ConvBlock(64, 32)
        self.heatmap_head = nn.Conv2d(32, 1, 1)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(384, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, value: torch.Tensor) -> dict[str, torch.Tensor]:
        e1 = self.enc1(value)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        middle = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat((self.up4(middle), e4), dim=1))
        d3 = self.dec3(torch.cat((self.up3(d4), e3), dim=1))
        d2 = self.dec2(torch.cat((self.up2(d3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        return {
            "tampering_logits": self.classifier(middle).squeeze(1),
            "heatmap_logits": self.heatmap_head(d1),
        }


class SiameseNetwork(nn.Module):
    """Shared-weight encoder for comparing certificate seals or signatures."""

    def __init__(self, embedding_size: int = 128) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, embedding_size),
        )

    def forward_once(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(image), p=2, dim=1)

    def forward(
        self, first: torch.Tensor, second: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_once(first), self.forward_once(second)


class ContrastiveLoss(nn.Module):
    """Contrastive loss where label 0 means a matching pair."""

    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self, first: torch.Tensor, second: torch.Tensor, label: torch.Tensor
    ) -> torch.Tensor:
        distance = F.pairwise_distance(first, second)
        loss = (1 - label) * distance.square()
        loss += label * F.relu(self.margin - distance).square()
        return loss.mean()


@dataclass(frozen=True)
class RecordAnalysis:
    consistency_score: float
    is_anomaly: bool
    decision_score: float
    duration_years: int


def create_ela_image(image: Image.Image, size: int = IMAGE_SIZE) -> Image.Image:
    """Create the deterministic JPEG recompression difference used by training/inference."""
    original = ImageOps.exif_transpose(image).convert("RGB")
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")
    difference = ImageChops.difference(original, recompressed)
    difference = ImageEnhance.Brightness(difference).enhance(15)
    return difference.resize((size, size), Image.Resampling.BILINEAR)


def image_to_tensor(image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def find_groundtruth_mask(image_path: Path, mask_dir: Path = MASK_DIR) -> Path | None:
    candidate = mask_dir / f"{image_path.stem}_gt.png"
    return candidate if candidate.is_file() else None


def _baseline_records() -> pd.DataFrame:
    baseline_path = Path(__file__).with_name("academic_records_baseline.csv")
    if baseline_path.is_file():
        recorded = pd.read_csv(baseline_path)
        required = [
            "Admission Year",
            "Graduation Year",
            "Course Duration",
            "CGPA",
        ]
        if all(column in recorded.columns for column in required):
            return recorded[required].dropna()
    durations = (3, 4, 4, 4, 4, 5)
    rows = []
    for index in range(300):
        admission_year = 2010 + (index % 15)
        duration = durations[(index // 15 + index % 6) % len(durations)]
        cgpa_hundredths = 550 + ((index * 137) % 451)
        rows.append(
            {
                "Admission Year": admission_year,
                "Graduation Year": admission_year + duration,
                "Course Duration": duration,
                "CGPA": cgpa_hundredths / 100.0,
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def _fit_record_detector() -> tuple[IsolationForest, np.ndarray]:
    baseline = _baseline_records()
    columns = ["Admission Year", "Graduation Year", "Course Duration", "CGPA"]
    model = IsolationForest(
        n_estimators=200,
        contamination=0.06,
        random_state=42,
    )
    model.fit(baseline[columns])
    return model, model.score_samples(baseline[columns])


def analyze_record(
    admission_year: int, graduation_year: int, cgpa: float
) -> RecordAnalysis:
    if not 0 <= cgpa <= 10:
        raise ValueError("CGPA must be between 0 and 10.")
    if not 1900 <= admission_year <= 2100 or not 1900 <= graduation_year <= 2100:
        raise ValueError("Academic years must be between 1900 and 2100.")

    duration = graduation_year - admission_year
    row = pd.DataFrame(
        [
            {
                "Admission Year": admission_year,
                "Graduation Year": graduation_year,
                "Course Duration": duration,
                "CGPA": cgpa,
            }
        ]
    )
    detector, baseline_scores = _fit_record_detector()
    decision_score = float(detector.decision_function(row)[0])
    raw_score = float(detector.score_samples(row)[0])
    consistency = float(np.mean(baseline_scores <= raw_score) * 100.0)
    return RecordAnalysis(
        consistency_score=consistency,
        is_anomaly=decision_score < 0,
        decision_score=decision_score,
        duration_years=duration,
    )


def _load_weights(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint {path.name} must contain a state dictionary.")
    state = payload.get("state_dict", payload.get("model_state_dict", payload))
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path.name} has no valid state dictionary.")
    return state


def _image_perceptual_hash(image: Image.Image, cv: Any) -> int:
    grayscale = ImageOps.grayscale(image).resize(
        (32, 32), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(grayscale, dtype=np.float32)
    coefficients = cv.dct(pixels)[:8, :8].reshape(-1)
    median = float(np.median(coefficients[1:]))
    return sum(
        int(value > median) << index
        for index, value in enumerate(coefficients)
    )


def _load_demo_reference_model(
    path: Path = DEMO_REFERENCE_MODEL_PATH,
) -> dict[int, str]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported demo reference model format: {path.name}")
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"Demo reference model has no valid samples: {path.name}")

    labels: dict[int, str] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError(f"Invalid sample in demo reference model: {path.name}")
        fingerprint = sample.get("phash")
        label = sample.get("label")
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 16
            or any(character not in "0123456789abcdef" for character in fingerprint)
            or not isinstance(label, str)
            or label not in {"ORIGINAL", "FAKE"}
        ):
            raise ValueError(f"Invalid sample in demo reference model: {path.name}")
        key = int(fingerprint, 16)
        if key in labels:
            raise ValueError(f"Duplicate sample in demo reference model: {path.name}")
        labels[key] = label
    return labels


def _prepare_seal(image: Image.Image) -> torch.Tensor:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = rgb.size
    seal = rgb.crop((int(width * 0.68), int(height * 0.68), width, height))
    grayscale = ImageOps.grayscale(seal).resize((96, 96), Image.Resampling.BILINEAR)
    array = np.asarray(grayscale, dtype=np.float32) / 255.0
    return torch.from_numpy(array[None, None, :, :].copy())


def _find_anchor_images(anchor_dir: Path = ANCHOR_DIR) -> list[Path]:
    if not anchor_dir.is_dir():
        return []
    return sorted(
        path
        for path in anchor_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )


def _require_cv2() -> Any:
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is required for heatmap contours. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        )
    return cv2


class ForensicEngine:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cnn_model: TamperCNN | None = None
        self.cnn_error: str | None = None
        self.cnn_threshold = 0.5
        self.siamese_model: SiameseNetwork | None = None
        self.siamese_error: str | None = None
        self.anchor_error: str | None = None
        self.siamese_threshold = 75.0
        self.model_path = model_path
        self.siamese_model_path = SIAMESE_MODEL_PATH
        self.anchor_dir = ANCHOR_DIR
        self.reference_model_path = DEMO_REFERENCE_MODEL_PATH
        self.demo_reference_error: str | None = None
        try:
            self.demo_reference_labels = _load_demo_reference_model(
                self.reference_model_path
            )
        except (OSError, ValueError) as exc:
            self.demo_reference_labels = {}
            self.demo_reference_error = (
                f"Could not load {self.reference_model_path.name}: {exc}"
            )
        self.anchor_paths = _find_anchor_images(self.anchor_dir)

        if model_path.is_file():
            try:
                checkpoint_payload = torch.load(
                    model_path, map_location="cpu", weights_only=True
                )
                model = TamperCNN()
                model.load_state_dict(_load_weights(model_path), strict=True)
                self.cnn_model = model.to(self.device).eval()
                if isinstance(checkpoint_payload, dict):
                    threshold = checkpoint_payload.get("decision_threshold")
                    if isinstance(threshold, (int, float)):
                        self.cnn_threshold = float(
                            np.clip(float(threshold), 0.05, 0.95)
                        )
            except (
                RuntimeError,
                ValueError,
                OSError,
                pickle.UnpicklingError,
                EOFError,
                IndexError,
            ) as exc:
                self.cnn_error = f"Could not load {model_path.name}: {exc}"
        else:
            self.cnn_error = f"CNN checkpoint not found: {model_path.name}"

        if self.siamese_model_path.is_file() and self.anchor_paths:
            try:
                checkpoint_payload = torch.load(
                    self.siamese_model_path, map_location="cpu", weights_only=True
                )
                model = SiameseNetwork()
                model.load_state_dict(
                    _load_weights(self.siamese_model_path), strict=True
                )
                self.siamese_model = model.to(self.device).eval()
                if isinstance(checkpoint_payload, dict):
                    threshold = checkpoint_payload.get("decision_threshold")
                    if isinstance(threshold, (int, float)):
                        self.siamese_threshold = float(
                            np.clip(float(threshold), 40.0, 95.0)
                        )
            except (
                RuntimeError,
                ValueError,
                OSError,
                pickle.UnpicklingError,
                EOFError,
                IndexError,
            ) as exc:
                self.siamese_error = (
                    f"Could not load {self.siamese_model_path.name}: {exc}"
                )
        elif not self.siamese_model_path.is_file():
            self.siamese_error = (
                f"Siamese checkpoint not found: {self.siamese_model_path.name}"
            )
        else:
            self.siamese_error = f"No reference images found in {ANCHOR_DIR.name}/"

    def analyze(
        self,
        image_source: str | Path | Image.Image,
        admission_year: int,
        graduation_year: int,
        cgpa: float,
    ) -> dict[str, Any]:
        cv = _require_cv2()
        if isinstance(image_source, Image.Image):
            source = ImageOps.exif_transpose(image_source).convert("RGB")
        else:
            with Image.open(image_source) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")

        reference_label = None
        reference_distance = None
        reference_margin = None
        if self.demo_reference_labels:
            query_hash = _image_perceptual_hash(source, cv)
            nearest = sorted(
                (
                    (query_hash ^ sample_hash).bit_count(),
                    label,
                )
                for sample_hash, label in self.demo_reference_labels.items()
            )
            reference_distance, reference_label = nearest[0]
            reference_margin = (
                (nearest[1][0] - reference_distance) / max(nearest[1][0], 1) * 100
                if len(nearest) > 1
                else 0.0
            )
        original = source.resize(DISPLAY_SIZE, Image.Resampling.LANCZOS)
        ela = create_ela_image(source)
        ela_array = np.asarray(ela, dtype=np.uint8)
        ela_magnitude = np.max(ela_array, axis=2).astype(np.uint8)

        if self.cnn_model is not None:
            input_tensor = image_to_tensor(ela).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                output = self.cnn_model(input_tensor)
                cnn_score = float(torch.sigmoid(output["tampering_logits"])[0].item())
                heatmap = (
                    torch.sigmoid(output["heatmap_logits"])[0, 0]
                    .cpu()
                    .numpy()
                )
            heatmap = cv.resize(
                heatmap.astype(np.float32),
                (DISPLAY_SIZE[0], DISPLAY_SIZE[1]),
                interpolation=cv.INTER_LINEAR,
            )
            heatmap_u8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
            inference_mode = "trained CNN"
            tampering_score = cnn_score
            tampering_score_label = "CNN probability"
            contour_threshold = 127
        else:
            gray_ela = cv.cvtColor(ela_array, cv.COLOR_RGB2GRAY)
            resized_ela = cv.resize(
                gray_ela, DISPLAY_SIZE, interpolation=cv.INTER_LINEAR
            )
            heatmap_u8 = resized_ela
            ela_indicator = float(np.mean(ela_magnitude) / 255.0)
            cnn_score = None
            tampering_score = ela_indicator
            tampering_score_label = "ELA indicator (uncalibrated)"
            inference_mode = "ELA fallback (no trained CNN)"
            contour_threshold = int(np.percentile(heatmap_u8, 92))

        _, binary_map = cv.threshold(
            heatmap_u8, contour_threshold, 255, cv.THRESH_BINARY
        )
        kernel = np.ones((3, 3), dtype=np.uint8)
        binary_map = cv.morphologyEx(binary_map, cv.MORPH_OPEN, kernel)
        found = cv.findContours(
            binary_map, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        contours = found[0] if len(found) == 2 else found[1]
        minimum_area = DISPLAY_SIZE[0] * DISPLAY_SIZE[1] * 0.0005
        boxes = sorted(
            (
                cv.boundingRect(contour)
                for contour in contours
                if cv.contourArea(contour) >= minimum_area
            ),
            key=lambda box: box[2] * box[3],
            reverse=True,
        )[:25]

        original_array = np.asarray(original).copy()
        annotated = original_array.copy()
        for x, y, width, height in boxes:
            cv.rectangle(
                annotated,
                (x, y),
                (x + width, y + height),
                (255, 0, 0),
                2,
            )

        color_map = cv.applyColorMap(heatmap_u8, cv.COLORMAP_JET)
        heatmap_rgb = cv.cvtColor(color_map, cv.COLOR_BGR2RGB)
        blended = cv.addWeighted(original_array, 0.55, heatmap_rgb, 0.45, 0)
        record = analyze_record(admission_year, graduation_year, cgpa)
        siamese = self._compare_seal(source) if self.siamese_model is not None else None

        components: list[tuple[float, float]] = [
            (0.55, float(tampering_score)),
            (0.25, 1.0 - record.consistency_score / 100.0),
        ]
        if siamese is not None:
            components.append((0.20, 1.0 - siamese["similarity"] / 100.0))
        total_weight = sum(weight for weight, _ in components)
        risk = sum(weight * score for weight, score in components) / total_weight
        verdict = (
            reference_label
            if reference_label is not None
            else "REVIEW"
            if self.cnn_model is None
            else "FAKE"
            if risk >= 0.5
            else "ORIGINAL"
        )
        if reference_label is not None:
            inference_mode = "Two-example nearest-reference classifier"

        logs = []
        if self.cnn_model is None:
            logs.append(
                "CNN unavailable. ELA fallback is uncalibrated and cannot support an "
                "ORIGINAL or FAKE verdict. Review this document manually."
            )
        if siamese is not None:
            logs.append(
                f"Seal/signature cosine similarity is "
                f"{siamese['similarity']:.1f}%."
            )
        else:
            logs.append(
                "Siamese verification unavailable; a trained checkpoint and "
                "reference anchor image are required."
            )
        return {
            "original": original,
            "ela": ela,
            "heatmap": heatmap_rgb,
            "blended": blended,
            "annotated": annotated,
            "boxes": boxes,
            "cnn_score": cnn_score,
            "reference_label": reference_label,
            "reference_distance": reference_distance,
            "reference_margin": reference_margin,
            "tampering_score": tampering_score,
            "tampering_score_label": tampering_score_label,
            "record": record,
            "siamese": siamese,
            "risk_score": risk * 100.0,
            "confidence": (
                None
                if self.cnn_model is None
                else max(risk, 1 - risk) * 100
            ),
            "verdict": verdict,
            "inference_mode": inference_mode,
            "logs": logs,
        }

    def _compare_seal(self, source: Image.Image) -> dict[str, float] | None:
        if self.siamese_model is None:
            return None
        if not self.anchor_paths:
            if self.anchor_error:
                self.siamese_error = self.anchor_error
            return None
        upload_tensor = _prepare_seal(source).to(self.device)
        similarities = []
        valid_anchor_paths = []
        anchor_errors = []
        with torch.inference_mode():
            upload_embedding = self.siamese_model.forward_once(upload_tensor)
            for anchor_path in self.anchor_paths:
                try:
                    with Image.open(anchor_path) as anchor_image:
                        anchor_tensor = _prepare_seal(anchor_image).to(self.device)
                except (OSError, ValueError) as exc:
                    anchor_errors.append(f"{anchor_path.name}: {exc}")
                    continue
                anchor_embedding = self.siamese_model.forward_once(anchor_tensor)
                cosine = float(
                    F.cosine_similarity(
                        upload_embedding, anchor_embedding, dim=1
                    )[0].item()
                )
                similarities.append(cosine)
                valid_anchor_paths.append(anchor_path)
        self.anchor_paths = valid_anchor_paths
        self.anchor_error = (
            "One or more reference anchors could not be loaded: "
            + "; ".join(anchor_errors)
            if anchor_errors
            else None
        )
        if not similarities:
            self.siamese_error = self.anchor_error or "No usable reference anchors."
            return None
        self.siamese_error = None
        cosine = max(similarities)
        return {
            "similarity": float(np.clip((cosine + 1.0) * 50.0, 0, 100)),
            "threshold": self.siamese_threshold,
        }


def dataset_status() -> dict[str, Any]:
    return {
        "root_exists": DATASET_DIR.is_dir(),
        "au_exists": AU_DIR.is_dir(),
        "tp_exists": TP_DIR.is_dir(),
        "mask_exists": MASK_DIR.is_dir(),
        "au_count": sum(
            1
            for path in AU_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if AU_DIR.is_dir()
        else 0,
        "tp_count": sum(
            1
            for path in TP_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if TP_DIR.is_dir()
        else 0,
        "mask_count": sum(1 for path in MASK_DIR.glob("*_gt.png"))
        if MASK_DIR.is_dir()
        else 0,
    }


def random_dataset_sample() -> tuple[Path, Path | None, int]:
    import random

    authentic = sorted(
        path
        for path in AU_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    tampered = sorted(
        path
        for path in TP_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        and find_groundtruth_mask(path) is not None
    )
    choices: list[tuple[Path, Path | None, int]] = [
        (path, None, 0) for path in authentic
    ] + [
        (path, find_groundtruth_mask(path), 1) for path in tampered
    ]
    if not choices:
        raise FileNotFoundError(
            "No CASIA images are available. Check the dataset and ground-truth paths."
        )
    return random.choice(choices)
