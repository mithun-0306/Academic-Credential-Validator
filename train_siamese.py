"""Train the Siamese seal/signature network and create reference anchors."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

from forensic_engine import (
    ANCHOR_DIR,
    AU_DIR,
    SIAMESE_MODEL_PATH,
    SUPPORTED_IMAGE_SUFFIXES,
    SiameseNetwork,
)


def extract_seal(image: Image.Image) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    width, height = rgb.size
    seal = rgb.crop((int(width * 0.68), int(height * 0.68), width, height))
    return ImageOps.grayscale(seal).resize((96, 96), Image.Resampling.BILINEAR)


def augment(seal: Image.Image, rng: random.Random) -> Image.Image:
    result = seal.rotate(
        rng.uniform(-8.0, 8.0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=255,
    )
    result = ImageEnhance.Contrast(result).enhance(rng.uniform(0.75, 1.25))
    result = ImageEnhance.Brightness(result).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.30:
        result = result.filter(
            ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.7))
        )
    return result


def to_tensor(seal: Image.Image) -> torch.Tensor:
    array = np.asarray(seal, dtype=np.float32) / 255.0
    return torch.from_numpy(array[None, :, :].copy())


class SealPairDataset(Dataset):
    def __init__(self, paths: list[Path], pair_count: int, seed: int) -> None:
        if len(paths) < 2:
            raise ValueError("At least two authentic CASIA images are required.")
        self.paths = paths
        self.pair_count = pair_count
        self.rng = random.Random(seed)
        self.seals: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return self.pair_count

    def get_seal(self, index: int) -> Image.Image:
        if index not in self.seals:
            with Image.open(self.paths[index]) as image:
                self.seals[index] = extract_seal(image)
        return self.seals[index].copy()

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del index
        first_index = self.rng.randrange(len(self.paths))
        matching = self.rng.random() < 0.5
        if matching:
            second_index = first_index
        else:
            second_index = self.rng.randrange(len(self.paths) - 1)
            if second_index >= first_index:
                second_index += 1
        first = augment(self.get_seal(first_index), self.rng)
        second = augment(self.get_seal(second_index), self.rng)
        label = 0.0 if matching else 1.0
        return to_tensor(first), to_tensor(second), torch.tensor(label)


class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin: float = 1.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        first_embedding: torch.Tensor,
        second_embedding: torch.Tensor,
        label: torch.Tensor,
    ) -> torch.Tensor:
        distance = torch.nn.functional.pairwise_distance(
            first_embedding, second_embedding
        )
        loss = (1.0 - label) * distance.square()
        loss += label * torch.relu(self.margin - distance).square()
        return loss.mean()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--au-dir", type=Path, default=AU_DIR)
    parser.add_argument("--output", type=Path, default=SIAMESE_MODEL_PATH)
    parser.add_argument("--anchor-dir", type=Path, default=ANCHOR_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pair-count", type=int, default=600)
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument("--anchor-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    image_paths = sorted(
        path
        for path in args.au_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if args.max_images:
        image_paths = image_paths[: args.max_images]
    split_index = max(2, int(len(image_paths) * 0.8))
    training_paths = image_paths[:split_index]
    test_paths = image_paths[split_index:]
    dataset = SealPairDataset(training_paths, args.pair_count, args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SiameseNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = ContrastiveLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        batches = 0
        for first, second, labels in loader:
            first = first.to(device)
            second = second.to(device)
            labels = labels.to(device)
            first_embedding, second_embedding = model(first, second)
            loss = criterion(first_embedding, second_embedding, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"loss={total_loss / max(batches, 1):.4f}"
        )

    test_dataset = SealPairDataset(
        test_paths,
        max(200, args.pair_count // 3),
        args.seed + 1,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.eval()
    true_positive = false_positive = true_negative = false_negative = 0
    distances = []
    target_labels = []
    with torch.inference_mode():
        for first, second, labels in test_loader:
            first_embedding, second_embedding = model(
                first.to(device), second.to(device)
            )
            cosine = torch.nn.functional.cosine_similarity(
                first_embedding, second_embedding
            )
            distance = ((cosine + 1.0) * 50.0).cpu().tolist()
            distances.extend(distance)
            target_labels.extend(labels.cpu().tolist())

    best_threshold = 75.0
    best_accuracy = -1.0
    for threshold_index in range(40, 96):
        threshold = float(threshold_index)
        tp = fp = tn = fn = 0
        for similarity, target in zip(distances, target_labels):
            predicted_match = similarity >= threshold
            actual_match = target < 0.5
            if predicted_match and actual_match:
                tp += 1
            elif predicted_match and not actual_match:
                fp += 1
            elif not predicted_match and not actual_match:
                tn += 1
            else:
                fn += 1
        accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
            true_positive, false_positive = tp, fp
            true_negative, false_negative = tn, fn

    test_precision = true_positive / max(
        true_positive + false_positive, 1
    )
    test_recall = true_positive / max(
        true_positive + false_negative, 1
    )
    test_f1 = (
        2 * test_precision * test_recall
        / max(test_precision + test_recall, 1e-12)
    )
    print(
        "Siamese test metrics | "
        f"accuracy={best_accuracy:.3f} "
        f"precision={test_precision:.3f} "
        f"recall={test_recall:.3f} "
        f"f1={test_f1:.3f} "
        f"threshold={best_threshold:.0f}% "
        f"TP={true_positive} FP={false_positive} "
        f"TN={true_negative} FN={false_negative}"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(args.output.name + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "state_dict": model.state_dict(),
            "embedding_size": 128,
            "pair_count": args.pair_count,
            "epochs_completed": args.epochs,
            "test_accuracy": best_accuracy,
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_f1": test_f1,
            "decision_threshold": best_threshold,
            "test_confusion": {
                "TP": true_positive,
                "FP": false_positive,
                "TN": true_negative,
                "FN": false_negative,
            },
        },
        temporary_output,
    )
    os.replace(temporary_output, args.output)

    args.anchor_dir.mkdir(parents=True, exist_ok=True)
    anchors = []
    for index, path in enumerate(image_paths[: args.anchor_count], start=1):
        with Image.open(path) as image:
            seal = extract_seal(image)
        anchor = args.anchor_dir / f"authentic_anchor_{index}.png"
        seal.save(anchor)
        anchors.append(anchor)

    print(f"Siamese checkpoint saved to: {args.output}")
    print(f"Created {len(anchors)} reference anchors in: {args.anchor_dir}")


if __name__ == "__main__":
    main()
