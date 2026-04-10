import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, io
from skimage.feature import hog
from skimage.transform import resize
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "outputs"
TRAIN_CAT_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\training_data\cats"
TRAIN_DOG_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\training_data\dogs"
TEST_CAT_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\testing_data\cats"
TEST_DOG_DIR = r"C:\Users\32431\Desktop\课题组\入门任务\2猫狗识别精准数据库\testing_data\dogs"
IMAGE_SIZE = (128, 128)
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
METRICS_REPORT_FILENAME = "svm_cat_dog_metrics_report.txt"
CM_FIG_FILENAME = "svm_cat_dog_confusion_matrix.png"


def extract_hog_features(image_path):
    img = io.imread(image_path)
    if img.ndim == 3:
        img = color.rgb2gray(img)
    img = resize(img, IMAGE_SIZE, anti_aliasing=True)
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False,
    )


def load_dataset(cat_dir, dog_dir):
    if not os.path.isdir(cat_dir):
        raise FileNotFoundError(f"Cat directory not found: {os.path.abspath(cat_dir)}")
    if not os.path.isdir(dog_dir):
        raise FileNotFoundError(f"Dog directory not found: {os.path.abspath(dog_dir)}")

    X = []
    y = []
    class_info = [("cat", cat_dir, 0), ("dog", dog_dir, 1)]
    for class_name, class_dir, label in class_info:
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(SUPPORTED_EXTS)]
        print(f"start loading {len(files)} {class_name} files")
        for filename in files:
            image_path = os.path.join(class_dir, filename)
            try:
                fd = extract_hog_features(image_path)
                X.append(fd)
                y.append(label)
            except Exception as e:
                print(f"skip unreadable image: {image_path}, reason: {e}")
    return np.array(X), np.array(y)


def plot_confusion_matrix(cm: np.ndarray, save_path: str) -> None:
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("SVM Confusion Matrix")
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


def write_metrics_report(report_path: str, acc: float, precision: float, recall: float, cm: np.ndarray, report: str) -> None:
    lines = [
        "Final Metrics - SVM",
        f"Accuracy: {acc:.4f}",
        f"Precision (dog=1): {precision:.4f}",
        f"Recall (dog=1): {recall:.4f}",
        "Confusion Matrix (rows=true, cols=pred):",
        "          pred_cat  pred_dog",
        f"true_cat      {cm[0, 0]:>5}     {cm[0, 1]:>5}",
        f"true_dog      {cm[1, 0]:>5}     {cm[1, 1]:>5}",
        "Classification Report:",
        report,
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Train cat dir: {TRAIN_CAT_DIR}")
    print(f"Train dog dir: {TRAIN_DOG_DIR}")
    print(f"Test cat dir: {TEST_CAT_DIR}")
    print(f"Test dog dir: {TEST_DOG_DIR}")

    X_train, y_train = load_dataset(TRAIN_CAT_DIR, TRAIN_DOG_DIR)
    X_test, y_test = load_dataset(TEST_CAT_DIR, TEST_DOG_DIR)

    print(f"train feature matrix shape: {X_train.shape}")
    print(f"train label shape: {y_train.shape}")
    print(f"test feature matrix shape: {X_test.shape}")
    print(f"test label shape: {y_test.shape}")

    if len(y_train) == 0 or len(y_test) == 0:
        raise ValueError("No valid images found. Please check dataset paths and image formats.")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Need both cat and dog samples to train a classifier.")

    print("start learning SVM.")
    model = make_pipeline(
        StandardScaler(),
        LinearSVC(random_state=42, max_iter=10000),
    )
    model.fit(X_train, y_train)
    print("finish learning SVM.")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(
        y_test,
        y_pred,
        target_names=["cat", "dog"],
        digits=4,
        zero_division=0,
    )

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (dog=1): {precision:.4f}")
    print(f"Recall (dog=1): {recall:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print("          pred_cat  pred_dog")
    print(f"true_cat      {cm[0, 0]:>5}     {cm[0, 1]:>5}")
    print(f"true_dog      {cm[1, 0]:>5}     {cm[1, 1]:>5}")
    print("Classification Report:")
    print(report)

    model_path = str(OUTPUT_DIR / "cat_dog_svm_hog.pkl")
    report_path = str(OUTPUT_DIR / METRICS_REPORT_FILENAME)
    cm_fig_path = str(OUTPUT_DIR / CM_FIG_FILENAME)
    joblib.dump(model, model_path, compress=3)
    write_metrics_report(report_path, acc, precision, recall, cm, report)
    plot_confusion_matrix(cm, cm_fig_path)
    print(f"output directory: {OUTPUT_DIR}")
    print(f"model saved to: {model_path}")
    print(f"metrics report saved to: {report_path}")
    print(f"confusion matrix figure saved to: {cm_fig_path}")
