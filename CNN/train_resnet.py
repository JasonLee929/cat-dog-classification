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
from torchvision.models import ResNet50_Weights

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
TRAIN_CAT_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\training_data\cats"
TRAIN_DOG_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\training_data\dogs"
TEST_CAT_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\testing_data\cats"
TEST_DOG_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\testing_data\dogs"
TRAIN_ROOT = os.path.dirname(TRAIN_CAT_DIR)
VAL_ROOT = os.path.dirname(TEST_CAT_DIR)
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0
EPOCHS_FROZEN = 5
EPOCHS_UNFROZEN = 5
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42
MODEL_FILENAME = "resnet50_cat_dog.pth"
METRICS_REPORT_FILENAME = "resnet50_metrics_report.txt"
CM_FIG_FILENAME = "resnet50_cat_dog_confusion_matrix.png"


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
    image_size: int = IMAGE_SIZE,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    _validate_split_dirs(TRAIN_CAT_DIR, TRAIN_DOG_DIR, "train")
    _validate_split_dirs(TEST_CAT_DIR, TEST_DOG_DIR, "validation")

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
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


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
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


def write_metrics_report(report_path: str, metrics: Dict[str, object]) -> None:
    cm = metrics["confusion_matrix"]
    lines = [
        "Final Validation Metrics (Best Model)",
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


def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("ResNet50 Confusion Matrix")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResNet50 for cat vs dog classification")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--image_size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--epochs_frozen", type=int, default=EPOCHS_FROZEN)
    parser.add_argument("--epochs_unfrozen", type=int, default=EPOCHS_UNFROZEN)
    parser.add_argument("--lr_head", type=float, default=LR_HEAD)
    parser.add_argument("--lr_finetune", type=float, default=LR_FINETUNE)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--save_path", type=str, default=MODEL_FILENAME)
    parser.add_argument("--report_path", type=str, default=METRICS_REPORT_FILENAME)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Train cat dir: {TRAIN_CAT_DIR}")
    print(f"Train dog dir: {TRAIN_DOG_DIR}")
    print(f"Test cat dir: {TEST_CAT_DIR}")
    print(f"Test dog dir: {TEST_DOG_DIR}")

    train_loader, val_loader, class_names = build_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )

    print(f"train sample count: {len(train_loader.dataset)}")
    print(f"validation sample count: {len(val_loader.dataset)}")
    print(f"class names: {class_names}")

    print("start learning ResNet50.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    save_path = str(OUTPUT_DIR / Path(args.save_path).name)
    report_path = str(OUTPUT_DIR / Path(args.report_path).name)
    cm_fig_path = str(OUTPUT_DIR / CM_FIG_FILENAME)

    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_head,
        weight_decay=args.weight_decay,
    )

    for epoch in range(args.epochs_frozen):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, class_names)
        print(
            f"[freeze stage] epoch {epoch + 1}/{args.epochs_frozen} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

    for param in model.parameters():
        param.requires_grad = True
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr_finetune,
        weight_decay=args.weight_decay,
    )

    for epoch in range(args.epochs_unfrozen):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, class_names)
        print(
            f"[finetune stage] epoch {epoch + 1}/{args.epochs_unfrozen} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_metrics['loss']:.4f}, val_acc={val_metrics['accuracy']:.4f}"
        )
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)

    print("finish learning ResNet50.")
    model.load_state_dict(best_state)
    final_metrics = evaluate(model, val_loader, criterion, device, class_names)
    cm = final_metrics["confusion_matrix"]

    print("Final metrics (SVM style):")
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"Precision (dog=1): {final_metrics['precision']:.4f}")
    print(f"Recall (dog=1): {final_metrics['recall']:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print("          pred_cat  pred_dog")
    print(f"true_cat      {cm[0, 0]:>5}     {cm[0, 1]:>5}")
    print(f"true_dog      {cm[1, 0]:>5}     {cm[1, 1]:>5}")
    print("Classification Report:")
    print(final_metrics["classification_report"])
    print(f"output directory: {OUTPUT_DIR}")
    print(f"model saved to: {save_path}")
    write_metrics_report(report_path, final_metrics)
    print(f"metrics report saved to: {report_path}")
    plot_confusion_matrix(cm, cm_fig_path)
    print(f"confusion matrix figure saved to: {cm_fig_path}")


if __name__ == "__main__":
    main()
