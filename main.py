from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid hanging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = ROOT_DIR / "vehicle"
FEATURE_CSV = ROOT_DIR / "vehicle_feature_dataset_3class.csv"
TARGET_SIZE = (100, 100)
HOG_CELLS_Y = 4
HOG_CELLS_X = 4
HOG_BINS = 9
COLOR_HIST_BINS = 8

CLASS_SPECS = [
    {"label": "bike", "display": "Bike", "folder": DATASET_ROOT / "Bikes"},
    {"label": "car", "display": "Car", "folder": DATASET_ROOT / "Cars"},
    {"label": "motorcycle", "display": "Motorcycle", "folder": DATASET_ROOT / "Motorcycles"},
]

FEATURE_COLUMNS = (
    ["Roundness", "Elongation", "EdgeDensity", "Avg_R", "Avg_G", "Avg_B"]
    + [f"HOG_{i}" for i in range(HOG_CELLS_Y * HOG_CELLS_X * HOG_BINS)]
    + [f"ColorHist_{i}" for i in range(3 * COLOR_HIST_BINS)]
)


def resize_nearest(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    old_h, old_w = img.shape[:2]
    row_idx = np.linspace(0, old_h - 1, new_h).astype(int)
    col_idx = np.linspace(0, old_w - 1, new_w).astype(int)
    grid_y, grid_x = np.meshgrid(row_idx, col_idx, indexing="ij")
    return img[grid_y, grid_x]


def to_uint8_image(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        if np.issubdtype(img.dtype, np.floating):
            if img.max() <= 1.0:
                img = (img * 255).clip(0, 255)
            else:
                img = img.clip(0, 255)
        img = img.astype(np.uint8)

    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)

    if img.shape[-1] == 4:
        alpha = img[:, :, 3] / 255.0
        rgb = img[:, :, :3]
        white_bg = np.ones_like(rgb, dtype=np.uint8) * 255
        img = (rgb * alpha[..., np.newaxis] + white_bg * (1 - alpha[..., np.newaxis])).astype(np.uint8)
    return img


def compute_roundness(mask: np.ndarray) -> float:
    area = np.sum(mask)
    if area == 0:
        return 0.0

    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=0)
    perimeter_mask = mask & (
        (~padded[:-2, 1:-1])
        | (~padded[2:, 1:-1])
        | (~padded[1:-1, :-2])
        | (~padded[1:-1, 2:])
    )
    perimeter = np.sum(perimeter_mask)

    if perimeter <= 0:
        return 0.0

    return float(4 * np.pi * area / (perimeter**2))


def compute_elongation(mask: np.ndarray) -> float:
    ys, xs = np.where(mask)
    if len(xs) < 2:
        return 0.0

    coords = np.column_stack((xs, ys))
    cov = np.cov(coords, rowvar=False)
    if cov.ndim != 2 or cov.shape != (2, 2):
        return 0.0

    eigvals = np.linalg.eigvalsh(cov)
    if eigvals[0] <= 0:
        return 0.0

    return float(np.sqrt(eigvals[1]) / np.sqrt(eigvals[0]))


def compute_hog_descriptor(gray: np.ndarray) -> np.ndarray:
    gray_f = gray.astype(np.float64) / 255.0
    gx = np.zeros_like(gray_f)
    gy = np.zeros_like(gray_f)
    gx[:, 1:-1] = gray_f[:, 2:] - gray_f[:, :-2]
    gy[1:-1, :] = gray_f[2:, :] - gray_f[:-2, :]

    magnitude = np.hypot(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), np.pi)
    bin_width = np.pi / HOG_BINS

    h, w = gray.shape
    row_splits = np.linspace(0, h, HOG_CELLS_Y + 1, dtype=int)
    col_splits = np.linspace(0, w, HOG_CELLS_X + 1, dtype=int)

    descriptor: list[float] = []
    for r in range(HOG_CELLS_Y):
        r0, r1 = row_splits[r], row_splits[r + 1]
        for c in range(HOG_CELLS_X):
            c0, c1 = col_splits[c], col_splits[c + 1]
            cell_mag = magnitude[r0:r1, c0:c1].ravel()
            cell_ori = orientation[r0:r1, c0:c1].ravel()
            cell_bins = np.floor(cell_ori / bin_width).astype(int)
            cell_bins = np.clip(cell_bins, 0, HOG_BINS - 1)

            hist = np.zeros(HOG_BINS, dtype=np.float64)
            for bin_idx in range(HOG_BINS):
                hist[bin_idx] = cell_mag[cell_bins == bin_idx].sum()

            norm = np.linalg.norm(hist)
            if norm > 0:
                hist = hist / norm
            descriptor.extend(hist.tolist())

    return np.array(descriptor, dtype=float)


def compute_color_histogram(img: np.ndarray, bins: int = COLOR_HIST_BINS) -> np.ndarray:
    hists = []
    for channel_idx in range(3):
        hist, _ = np.histogram(img[:, :, channel_idx], bins=bins, range=(0, 256))
        hist = hist.astype(np.float64)
        sum_hist = hist.sum()
        if sum_hist > 0:
            hist /= sum_hist
        hists.extend(hist.tolist())
    return np.array(hists, dtype=float)


def extract_features(img_raw: np.ndarray) -> np.ndarray:
    img_raw = to_uint8_image(img_raw)
    img = resize_nearest(img_raw, TARGET_SIZE[0], TARGET_SIZE[1])

    gray = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)

    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    current_max = 0.0
    threshold = 0
    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0.0
    weight_background = 0.0

    for i in range(256):
        weight_background += hist[i]
        if weight_background == 0:
            continue
        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break
        sum_background += i * hist[i]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        between_var = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if between_var > current_max:
            current_max = between_var
            threshold = i

    mask = gray < threshold
    if np.sum(mask) == 0 or np.sum(mask) == mask.size:
        mask = gray < gray.mean()

    roundness = compute_roundness(mask)
    elongation = compute_elongation(mask)

    edge_density = float(np.mean(np.hypot(np.gradient(gray.astype(float), axis=1), np.gradient(gray.astype(float), axis=0)) > 18.0))

    object_pixels = img[mask]
    if object_pixels.size > 0:
        avg_r, avg_g, avg_b = object_pixels.mean(axis=0)
    else:
        avg_r = avg_g = avg_b = 0.0

    # FIX 2: Hellinger Kernel - Ép Histogram về phân phối chuẩn bằng căn bậc 2
    hog_features = np.sqrt(compute_hog_descriptor(gray))
    color_hist = np.sqrt(compute_color_histogram(img))

    basic_features = np.array([roundness, elongation, edge_density, avg_r, avg_g, avg_b], dtype=float)
    return np.concatenate([basic_features, hog_features, color_hist]).astype(float)


def iter_image_files(folder: Path) -> list[Path]:
    supported = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([path for path in folder.rglob("*") if path.suffix.lower() in supported and path.is_file()])


def build_dataset() -> pd.DataFrame:
    rows: list[list[object]] = []

    for spec in CLASS_SPECS:
        folder = spec["folder"]
        image_paths = iter_image_files(folder)
        if not image_paths:
            print(f"[WARN] No images found in {folder}")
            continue

        for image_path in image_paths:
            try:
                img_raw = plt.imread(image_path)
                feature_vec = extract_features(img_raw)
                rows.append([*feature_vec.tolist(), spec["label"], spec["display"], str(image_path)])
            except Exception as exc:
                print(f"[WARN] Failed to process {image_path}: {exc}")

    df = pd.DataFrame(
        rows,
        columns=[*FEATURE_COLUMNS, "Label", "DisplayLabel", "ImagePath"],
    )
    df.to_csv(FEATURE_CSV, index=False)
    print(f"Saved feature dataset to {FEATURE_CSV}")
    return df


def normal_log_pdf(x: float, mu: float, var: float) -> float:
    # Cập nhật dùng Variance thay cho Sigma
    return float(-0.5 * np.log(2 * np.pi * var) - ((x - mu) ** 2) / (2 * var))


class GaussianBayesClassifier:
    def fit(self, X: np.ndarray, y: np.ndarray, class_labels: list[str] | None = None) -> "GaussianBayesClassifier":
        if class_labels is None:
            self.class_labels_ = list(np.unique(y))
        else:
            self.class_labels_ = [label for label in class_labels if label in set(y)]
        
        self.class_priors_ = {}
        self.class_means_ = {}
        self.class_vars_ = {} 

        # FIX 1: Var Smoothing - Tránh lỗi chia cho 0
        var_smoothing = 1e-3 * np.var(X, axis=0).max()

        for label in self.class_labels_:
            class_rows = X[y == label]
            self.class_priors_[label] = class_rows.shape[0] / X.shape[0]
            self.class_means_[label] = class_rows.mean(axis=0)
            self.class_vars_[label] = class_rows.var(axis=0) + var_smoothing

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = []
        for x in X:
            class_scores = []
            for label in self.class_labels_:
                prior = np.log(self.class_priors_[label])
                mean = self.class_means_[label]
                var = self.class_vars_[label]
                
                log_likelihood = 0.0
                for i, value in enumerate(x):
                    log_likelihood += normal_log_pdf(value, mean[i], var[i])
                class_scores.append(prior + log_likelihood)

            class_scores = np.array(class_scores)
            # Log-sum-exp trick - Chống tràn số
            class_scores = class_scores - np.max(class_scores)
            posterior = np.exp(class_scores)
            posterior = posterior / posterior.sum() if posterior.sum() > 0 else np.full_like(posterior, 1 / len(posterior))
            probs.append(posterior)

        return np.array(probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        class_labels = np.asarray(self.class_labels_)
        return class_labels[np.argmax(proba, axis=1)]


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap=plt.cm.Blues, values_format="d")
    plt.title("Confusion Matrix - Vehicle Classification")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.show()


# Cập nhật thêm biến scaler để ảnh lẻ cũng được scale đúng tỷ lệ
def predict_single_image(classifier: GaussianBayesClassifier, scaler: StandardScaler, image_path: Path, class_labels: list[str]) -> None:
    img_raw = plt.imread(image_path)
    query = extract_features(img_raw).reshape(1, -1)
    
    # Scale feature của ảnh mới
    query = scaler.transform(query)
    
    proba = classifier.predict_proba(query)[0]
    pred = classifier.predict(query)[0]

    print(f"\nInput image: {image_path}")
    print("Features (Scaled):", np.round(query[0][:5], 4), "...") # In 5 giá trị đầu tượng trưng
    for label, score in zip(class_labels, proba):
        print(f"P({label}) = {score:.4f}")
    print(f"Predicted label: {pred}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(to_uint8_image(img_raw))
    plt.title("Input Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.bar(class_labels, proba, color=["crimson", "goldenrod", "seagreen"])
    plt.ylim(0, 1.05)
    plt.title("Posterior Probability")
    plt.xlabel("Class")
    plt.ylabel("Probability")
    for i, value in enumerate(proba):
        plt.text(i, value + 0.02, f"{value:.2f}", ha="center")

    plt.tight_layout()
    plt.show()


def main() -> None:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    # Load from CSV if it exists, otherwise build dataset
    if FEATURE_CSV.exists():
        print(f"Loading dataset from {FEATURE_CSV}...")
        df = pd.read_csv(FEATURE_CSV)
        missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_columns:
            print("Cached CSV schema is outdated. Rebuilding dataset with new features...")
            df = build_dataset()
        else:
            print(f"Loaded {len(df)} samples from cache")
    else:
        print(f"Building dataset from {DATASET_ROOT}...")
        df = build_dataset()
        if df.empty:
            raise RuntimeError("No training data was collected from vehicle dataset.")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["Label"].to_numpy(dtype=str)
    class_labels = [spec["label"] for spec in CLASS_SPECS]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # FIX 3: Áp dụng Feature Scaling để đồng bộ thang đo
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    classifier = GaussianBayesClassifier().fit(X_train, y_train, class_labels=class_labels)
    y_pred = classifier.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("\nTest accuracy:", f"{accuracy:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred, digits=4))

    plot_confusion_matrix(y_test, y_pred, labels=class_labels)

    sample_predictions = df.sample(min(3, len(df)), random_state=42)["ImagePath"].tolist()
    for sample_path in sample_predictions:
        # Pass scaler vào hàm predict_single_image
        predict_single_image(classifier, scaler, Path(sample_path), class_labels)


if __name__ == "__main__":
    main()