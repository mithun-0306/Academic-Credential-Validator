"""Train the CASIA ELA tampering classifier and localization network."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from forensic_engine import (
    AU_DIR,
    IMAGE_SIZE,
    MASK_DIR,
    MODEL_PATH,
    SUPPORTED_IMAGE_SUFFIXES,
    TP_DIR,
    TamperCNN,
    create_ela_image,
    find_groundtruth_mask,
    image_to_tensor,
)


def augment_training_image(image: Image.Image) -> Image.Image:
    augmented = image
    if random.random() < 0.8:
        augmented = ImageEnhance.Contrast(augmented).enhance(
            random.uniform(0.80, 1.20)
        )
    if random.random() < 0.8:
        augmented = ImageEnhance.Brightness(augmented).enhance(
            random.uniform(0.85, 1.15)
        )
    return augmented


class CasiaElaDataset(Dataset):
    def __init__(
        self,
        au_dir: Path,
        tp_dir: Path,
        mask_dir: Path,
        max_per_class: int | None = None,
    ) -> None:
        self.samples: list[tuple[Path, Path | None, int]] = []
        self.training = True
        authentic = sorted(
            path
            for path in au_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        tampered = sorted(
            path
            for path in tp_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
        if max_per_class is not None:
            authentic = authentic[:max_per_class]
            tampered = tampered[:max_per_class]

        self.samples.extend((path, None, 0) for path in authentic)
        missing_masks = []
        for path in tampered:
            mask_path = find_groundtruth_mask(path, mask_dir)
            if mask_path is None:
                missing_masks.append(path.name)
                continue
            self.samples.append((path, mask_path, 1))

        if missing_masks:
            print(
                f"Skipped {len(missing_masks)} tampered image(s) without a matching "
                f"mask; first missing image: {missing_masks[0]}"
            )
        if not authentic:
            raise FileNotFoundError(f"No authentic images found in {au_dir}")
        if not any(label == 1 for _, _, label in self.samples):
            raise FileNotFoundError(
                f"No tampered images with matching *_gt.png masks found in {tp_dir}"
            )

    def train(self) -> "CasiaElaDataset":
        self.training = True
        return self

    def eval(self) -> "CasiaElaDataset":
        self.training = False
        return self

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_path, mask_path, label = self.samples[index]
        with Image.open(image_path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            if self.training:
                image = augment_training_image(image)
                ela = create_ela_image(image, IMAGE_SIZE)
            else:
                ela = create_ela_image(image, IMAGE_SIZE)
        input_tensor = image_to_tensor(ela, IMAGE_SIZE)

        if mask_path is None:
            mask_array = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
        else:
            with Image.open(mask_path) as opened_mask:
                mask = ImageOps.grayscale(opened_mask).resize(
                    (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST
                )
                mask_array = (np.asarray(mask, dtype=np.uint8) > 127).astype(
                    np.float32
                )
        mask_tensor = torch.from_numpy(mask_array[None, :, :].copy())
        label_tensor = torch.tensor(float(label), dtype=torch.float32)
        return input_tensor, mask_tensor, label_tensor


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = CasiaElaDataset(
        args.au_dir, args.tp_dir, args.mask_dir, args.max_per_class
    )
    if len(dataset) < 2:
        raise ValueError("At least two valid images are required to train.")
    test_size = max(1, int(len(dataset) * 0.1))
    validation_size = max(1, int(len(dataset) * 0.1))
    training_size = len(dataset) - validation_size - test_size
    if training_size < 1:
        raise ValueError("Dataset is too small for train, validation, and test splits.")
    label_indices = {0: [], 1: []}
    for index, (_, _, label) in enumerate(dataset.samples):
        label_indices[int(label)].append(index)
    for indices in label_indices.values():
        random.shuffle(indices)
    training_indices = []
    validation_indices = []
    test_indices = []
    for indices in label_indices.values():
        class_test_size = max(1, int(len(indices) * test_size / max(len(dataset.samples), 1)))
        class_validation_size = max(
            1,
            int(len(indices) * validation_size / max(len(dataset.samples), 1)),
        )
        test_indices.extend(indices[:class_test_size])
        validation_indices.extend(
            indices[class_test_size:class_test_size + class_validation_size]
        )
        training_indices.extend(indices[class_test_size + class_validation_size:])
    random.shuffle(training_indices)
    random.shuffle(validation_indices)
    random.shuffle(test_indices)
    training_set = Subset(dataset, training_indices)
    validation_set = Subset(dataset, validation_indices)
    test_set = Subset(dataset, test_indices)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        training_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = TamperCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    class_counts = np.bincount(
        [int(label) for _, _, label in dataset.samples],
        minlength=2,
    )
    authentic_count = max(int(class_counts[0]), 1)
    tampered_count = max(int(class_counts[1]), 1)
    tampered_weight = torch.tensor(
        [authentic_count / tampered_count], dtype=torch.float32, device=device
    )
    classification_loss = nn.BCEWithLogitsLoss(pos_weight=tampered_weight)
    segmentation_loss = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_name(args.output.name + ".tmp")

    for epoch in range(1, args.epochs + 1):
        dataset.train()
        model.train()
        train_loss_total = 0.0
        train_batches = 0
        for inputs, masks, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs)
            loss = classification_loss(output["tampering_logits"], labels)
            loss += segmentation_loss(output["heatmap_logits"], masks)
            loss.backward()
            optimizer.step()
            train_loss_total += float(loss.detach().item())
            train_batches += 1

        dataset.eval()
        model.eval()
        validation_loss_total = 0.0
        validation_batches = 0
        correct_predictions = 0
        validation_samples = 0
        validation_probabilities = []
        validation_targets = []
        with torch.inference_mode():
            for inputs, masks, labels in validation_loader:
                inputs = inputs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                output = model(inputs)
                loss = classification_loss(output["tampering_logits"], labels)
                loss += segmentation_loss(output["heatmap_logits"], masks)
                validation_loss_total += float(loss.item())
                validation_batches += 1
                probabilities = torch.sigmoid(output["tampering_logits"])
                validation_probabilities.extend(probabilities.cpu().tolist())
                validation_targets.extend(labels.cpu().tolist())
                predicted = probabilities >= 0.5
                correct_predictions += int((predicted == labels.bool()).sum().item())
                validation_samples += int(labels.numel())

        train_loss = train_loss_total / max(train_batches, 1)
        validation_loss = validation_loss_total / max(validation_batches, 1)
        validation_accuracy = correct_predictions / max(validation_samples, 1)
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold_index in range(5, 96):
            threshold = threshold_index / 100.0
            tp = sum(
                probability >= threshold and target >= 0.5
                for probability, target in zip(
                    validation_probabilities, validation_targets
                )
            )
            fp = sum(
                probability >= threshold and target < 0.5
                for probability, target in zip(
                    validation_probabilities, validation_targets
                )
            )
            fn = sum(
                probability < threshold and target >= 0.5
                for probability, target in zip(
                    validation_probabilities, validation_targets
                )
            )
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        scheduler.step(validation_loss)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"validation_loss={validation_loss:.4f} | "
            f"validation_accuracy={validation_accuracy:.3f} | "
            f"decision_threshold={best_threshold:.2f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "format_version": 1,
                    "state_dict": model.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "labels": {"authentic": 0, "tampered": 1},
                    "best_validation_loss": best_validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "authentic_count": authentic_count,
                    "tampered_count": tampered_count,
                    "epochs_completed": epoch,
                    "decision_threshold": best_threshold,
                    "validation_f1": best_f1,
                },
                temporary_output,
            )
            os.replace(temporary_output, args.output)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.early_stopping:
                print(
                    f"Early stopping after {epoch} epochs "
                    f"(no improvement for {args.early_stopping} epochs)."
                )
                break

    if args.output.is_file():
        checkpoint_payload = torch.load(
            args.output,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint_payload["state_dict"], strict=True)
    model.eval()
    decision_threshold = float(checkpoint_payload.get("decision_threshold", 0.5))
    true_positive = 0
    false_positive = 0
    true_negative = 0
    false_negative = 0
    with torch.inference_mode():
        for inputs, _, labels in test_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)["tampering_logits"]
            predicted = torch.sigmoid(logits) >= decision_threshold
            target = labels.bool()
            true_positive += int((predicted & target).sum().item())
            false_positive += int((predicted & ~target).sum().item())
            true_negative += int((~predicted & ~target).sum().item())
            false_negative += int((~predicted & target).sum().item())

    test_total = true_positive + true_negative + false_positive + false_negative
    test_accuracy = (true_positive + true_negative) / max(test_total, 1)
    test_precision = true_positive / max(true_positive + false_positive, 1)
    test_recall = true_positive / max(true_positive + false_negative, 1)
    print(
        "Test metrics | "
        f"accuracy={test_accuracy:.3f} "
        f"precision={test_precision:.3f} "
        f"recall={test_recall:.3f} "
        f"threshold={decision_threshold:.2f} "
        f"TP={true_positive} FP={false_positive} "
        f"TN={true_negative} FN={false_negative}"
    )
    checkpoint_payload.update(
        {
            "test_accuracy": test_accuracy,
            "test_precision": test_precision,
            "test_recall": test_recall,
            "test_confusion": {
                "TP": true_positive,
                "FP": false_positive,
                "TN": true_negative,
                "FN": false_negative,
            },
        }
    )
    torch.save(checkpoint_payload, args.output)

    print(f"Best checkpoint saved to: {args.output}")
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--au-dir", type=Path, default=AU_DIR)
    parser.add_argument("--tp-dir", type=Path, default=TP_DIR)
    parser.add_argument("--mask-dir", type=Path, default=MASK_DIR)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--early-stopping", type=int, default=3)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional limit per class for a faster development run.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.workers < 0
        or args.early_stopping < 1
    ):
        parser.error(
            "epochs, batch-size, and early-stopping must be positive; "
            "workers cannot be negative."
        )
    if args.max_per_class is not None and args.max_per_class < 1:
        parser.error("max-per-class must be positive when supplied.")
    return args


if __name__ == "__main__":
    train(parse_args())
