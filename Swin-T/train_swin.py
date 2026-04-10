import argparse
import copy
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import Swin_T_Weights

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
DATASET_ROOT = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库"
TRAIN_ROOT = os.path.join(DATASET_ROOT, "training_data")
VAL_ROOT = os.path.join(DATASET_ROOT, "testing_data")
TRAIN_CAT_DIR = os.path.join(TRAIN_ROOT, "cats")
TRAIN_DOG_DIR = os.path.join(TRAIN_ROOT, "dogs")
VAL_CAT_DIR = os.path.join(VAL_ROOT, "cats")
VAL_DOG_DIR = os.path.join(VAL_ROOT, "dogs")
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42
MODEL_FILENAME = "swin_t_cat_dog.pth"
MODEL_ALIAS_FILENAME = "Swin-T_cat_dog.pth"
METRICS_REPORT_FILENAME = "Swin-T_cat_dog_metrics_report.txt"
CM_FIG_FILENAME = "Swin-T_cat_dog_confusion_matrix.png"


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _count_image_files(directory: str) -> int:
    files = os.listdir(directory)
    return sum(1 for f in files if f.lower().endswith(SUPPORTED_EXTS))


def _validate_split_dirs(cat_dir: str, dog_dir: str, split_name: str) -> None:
    if not os.path.isdir(cat_dir):
        raise FileNotFoundError(f"Cat directory not found: {os.path.abspath(cat_dir)}")
    if not os.path.isdir(dog_dir):
        raise FileNotFoundError(f"Dog directory not found: {os.path.abspath(dog_dir)}")
    print(f"start loading {_count_image_files(cat_dir)} cat files for {split_name}")
    print(f"start loading {_count_image_files(dog_dir)} dog files for {split_name}")


def build_dataloaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    _validate_split_dirs(TRAIN_CAT_DIR, TRAIN_DOG_DIR, "train")
    _validate_split_dirs(VAL_CAT_DIR, VAL_DOG_DIR, "validation")

    weights = Swin_T_Weights.DEFAULT
    val_transform = weights.transforms()
    mean = getattr(val_transform, "mean", [0.485, 0.456, 0.406])
    std = getattr(val_transform, "std", [0.229, 0.224, 0.225])

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    train_dataset = datasets.ImageFolder(root=TRAIN_ROOT, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=VAL_ROOT, transform=val_transform)

    if train_dataset.classes != val_dataset.classes:
        raise ValueError(f"Class mismatch: train={train_dataset.classes}, val={val_dataset.classes}")
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("No valid images found. Please check dataset paths and image formats.")
    if len(train_dataset.classes) < 2:
        raise ValueError("Need both cat and dog samples to train a classifier.")

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, train_dataset.classes


def build_model(num_classes: int = 2) -> nn.Module:
    weights = Swin_T_Weights.DEFAULT
    model = models.swin_t(weights=weights)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, num_classes)
    return model


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str],
) -> Dict[str, object]:
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_labels: List[int] = []

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = running_loss / len(dataloader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, pos_label=1, zero_division=0)
    recall = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    report = classification_report(
        all_labels, all_preds, target_names=class_names, digits=4, zero_division=0
    )

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Swin-T Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, ["cat", "dog"])
    plt.yticks(ticks, ["cat", "dog"])
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def write_metrics_report(report_path: str, metrics: Dict[str, object]) -> None:
    cm = metrics["confusion_matrix"]
    lines = [
        "Final Validation Metrics (Best Model) - Swin-T",
        f"Accuracy: {metrics['accuracy']:.4f}",
        f"Precision (dog=1): {metrics['precision']:.4f}",
        f"Recall (dog=1): {metrics['recall']:.4f}",
        "Confusion Matrix (rows=true, cols=pred):",
        "          pred_cat  pred_dog",
        f"true_cat      {cm[0, 0]:>5}     {cm[0, 1]:>5}",
        f"true_dog      {cm[1, 0]:>5}     {cm[1, 1]:>5}",
        "Classification Report:",
        str(metrics["classification_report"]),
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Swin-T for cat vs dog classification")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Train cat dir: {TRAIN_CAT_DIR}")
    print(f"Train dog dir: {TRAIN_DOG_DIR}")
    print(f"Validation cat dir: {VAL_CAT_DIR}")
    print(f"Validation dog dir: {VAL_DOG_DIR}")

    train_loader, val_loader, class_names = build_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"train sample count: {len(train_loader.dataset)}")
    print(f"validation sample count: {len(val_loader.dataset)}")
    print(f"class names: {class_names}")

    print("start learning Swin-T.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    best_model_path = str(OUTPUT_DIR / MODEL_FILENAME)

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, class_names)
        print(
            f"[epoch {epoch + 1}/{args.epochs}] "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, best_model_path)

    print("finish learning Swin-T.")
    model.load_state_dict(best_state)
    final_metrics = evaluate(model, val_loader, criterion, device, class_names)
    cm = final_metrics["confusion_matrix"]

    print("Final metrics (SVM/ResNet style):")
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"Precision (dog=1): {final_metrics['precision']:.4f}")
    print(f"Recall (dog=1): {final_metrics['recall']:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print("          pred_cat  pred_dog")
    print(f"true_cat      {cm[0, 0]:>5}     {cm[0, 1]:>5}")
    print(f"true_dog      {cm[1, 0]:>5}     {cm[1, 1]:>5}")
    print("Classification Report:")
    print(final_metrics["classification_report"])

    alias_model_path = str(OUTPUT_DIR / MODEL_ALIAS_FILENAME)
    torch.save(best_state, alias_model_path)

    report_path = str(OUTPUT_DIR / METRICS_REPORT_FILENAME)
    write_metrics_report(report_path, final_metrics)
    cm_fig_path = str(OUTPUT_DIR / CM_FIG_FILENAME)
    plot_confusion_matrix(cm, cm_fig_path)

    print(f"output directory: {OUTPUT_DIR}")
    print(f"best model saved to: {best_model_path}")
    print(f"alias model saved to: {alias_model_path}")
    print(f"metrics report saved to: {report_path}")
    print(f"confusion matrix figure saved to: {cm_fig_path}")


if __name__ == "__main__":
    main()
