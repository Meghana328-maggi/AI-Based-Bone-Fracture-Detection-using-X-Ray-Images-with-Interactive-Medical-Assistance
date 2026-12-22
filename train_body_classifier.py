"""CPU-friendly training & evaluation for the 7-class X-ray Body-Part Classifier."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from body_part_classifier import (
    CLASS_MAPPING_PATH,
    CLASSIFIER_WEIGHTS_PATH,
    build_classifier_model,
)

APP_DIR = Path(__file__).resolve().parent
DATA_ROOT = APP_DIR / "datasets" / "body_part_classifier"
RESULTS_DIR = APP_DIR / "results"
MODELS_DIR = APP_DIR / "models"
CHECKPOINT_PATH = MODELS_DIR / "body_part_classifier_last.pt"


def build_dataloaders(batch_size: int = 16) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], np.ndarray]:
    """Create train (class-balanced), valid, and test DataLoaders with workers=0 for CPU safety."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(DATA_ROOT / "train", transform=train_tf)
    valid_ds = datasets.ImageFolder(DATA_ROOT / "valid", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA_ROOT / "test", transform=eval_tf)

    targets = np.array(train_ds.targets)
    class_counts = np.bincount(targets)
    # Inverse square-root class weighting prevents minority overfitting while balancing Ankle/Knee
    class_weights = 1.0 / np.sqrt(np.maximum(class_counts, 1))
    sample_weights = torch.DoubleTensor(class_weights[targets])
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    loss_weights = (class_counts.sum() / (len(class_counts) * np.maximum(class_counts, 1))).astype(np.float32)
    return train_loader, valid_loader, test_loader, train_ds.classes, loss_weights


def evaluate_split(model: nn.Module, loader: DataLoader, classes: List[str]) -> Dict[str, object]:
    """Evaluate classifier on a validation or test DataLoader."""
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_confs: List[float] = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())

    acc = accuracy_score(all_targets, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds)
    cls_report = classification_report(
        all_targets, all_preds, target_names=classes, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(acc),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "mean_confidence": float(np.mean(all_confs)) if all_confs else 0.0,
    }


def save_confusion_matrix_plot(cm: np.ndarray, classes: List[str], out_path: Path) -> None:
    """Save a readable confusion matrix PNG for the 7-class body-part classifier."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True Body Region",
        xlabel="Predicted Body Region",
        title="7-Class Body-Part Classifier Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def train_classifier(epochs: int = 8, batch_size: int = 16, lr: float = 3e-4, resume: bool = False) -> None:
    """Train MobileNetV3-Large on CPU with checkpointing, select best val F1, and evaluate test set."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, valid_loader, test_loader, classes, loss_weights = build_dataloaders(batch_size=batch_size)
    print("Classes:", classes)
    print("Batches -> train:", len(train_loader), "valid:", len(valid_loader), "test:", len(test_loader))

    model = build_classifier_model(num_classes=len(classes), pretrained=True)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(loss_weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch = 1
    best_val_f1 = -1.0
    history: List[Dict[str, float]] = []

    if resume and CHECKPOINT_PATH.exists():
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_f1 = ckpt["best_val_f1"]
        history = ckpt.get("history", [])
        print(f"Resumed from epoch {ckpt['epoch']} (best_val_f1={best_val_f1:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for step, (images, labels) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += images.size(0)

            if step % 120 == 0 or step == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} [{step}/{len(train_loader)}] "
                    f"loss={running_loss/total:.4f} acc={correct/total:.4f}",
                    flush=True,
                )

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_metrics = evaluate_split(model, valid_loader, classes)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:2d}/{epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_acc": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )

        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = float(val_metrics["macro_f1"])
            torch.save(
                {"classes": classes, "state_dict": model.state_dict()},
                CLASSIFIER_WEIGHTS_PATH,
            )
            CLASS_MAPPING_PATH.write_text(
                json.dumps({"classes": classes, "architecture": "mobilenet_v3_large"}, indent=2),
                encoding="utf-8",
            )
            print(f"  -> Saved new best classifier (val_macro_f1={best_val_f1:.4f})")

        torch.save(
            {
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "history": history,
            },
            CHECKPOINT_PATH,
        )

    # Load best checkpoint for independent test evaluation
    best_ckpt = torch.load(CLASSIFIER_WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["state_dict"])

    val_final = evaluate_split(model, valid_loader, classes)
    test_final = evaluate_split(model, test_loader, classes)
    save_confusion_matrix_plot(
        np.array(test_final["confusion_matrix"]),
        classes,
        RESULTS_DIR / "body_part_classifier_confusion_matrix.png",
    )

    report_payload = {
        "architecture": "mobilenet_v3_large",
        "classes": classes,
        "epochs_trained": len(history),
        "history": history,
        "validation": val_final,
        "test": test_final,
    }
    (RESULTS_DIR / "body_part_classifier_report.json").write_text(
        json.dumps(report_payload, indent=2),
        encoding="utf-8",
    )

    print("\n=== BODY-PART CLASSIFIER TEST EVALUATION ===")
    print(f"  Accuracy        : {test_final['accuracy']:.4f}")
    print(f"  Macro Precision : {test_final['macro_precision']:.4f}")
    print(f"  Macro Recall    : {test_final['macro_recall']:.4f}")
    print(f"  Macro F1-Score  : {test_final['macro_f1']:.4f}")
    for cls_name in classes:
        row = test_final["classification_report"][cls_name]
        print(
            f"    {cls_name:10s} | P={row['precision']:.4f} R={row['recall']:.4f} "
            f"F1={row['f1-score']:.4f} (n={int(row['support'])})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_classifier(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, resume=args.resume)
