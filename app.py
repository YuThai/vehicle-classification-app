from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler # <--- Thêm dòng này

from main import CLASS_SPECS, DATASET_ROOT, GaussianBayesClassifier, extract_features, FEATURE_CSV, FEATURE_COLUMNS

st.set_page_config(page_title="Vehicle Classification", page_icon="🚗", layout="wide")

@st.cache_resource
def load_training_data():
    """Load dataset from CSV and train classifier (cached)"""
    if FEATURE_CSV.exists():
        df = pd.read_csv(FEATURE_CSV)
        # Kiểm tra xem file CSV cũ có bị thiếu cột so với bản 174 features không
        missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_columns:
            print("File CSV cũ đã lỗi thời. Đang trích xuất lại toàn bộ dữ liệu (sẽ mất một chút thời gian)...")
            from main import build_dataset
            df = build_dataset()
        else:
            print(f"Loaded {len(df)} samples from cache")
    else:
        print(f"Building dataset from {DATASET_ROOT}...")
        from main import build_dataset
        df = build_dataset()
        if df.empty:
            raise RuntimeError("No training data was collected from vehicle dataset.")
    
    # Ép dùng chuẩn FEATURE_COLUMNS thay vì đếm cột thủ công
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["Label"].to_numpy(dtype=str)
    class_labels = [spec["label"] for spec in CLASS_SPECS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Khởi tạo và áp dụng StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    classifier = GaussianBayesClassifier().fit(X_train, y_train, class_labels=class_labels)
    y_pred = classifier.predict(X_test)
    test_accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, digits=4)
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    
    return df, classifier, scaler, test_accuracy, report, cm, class_labels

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


def get_display_name(label: str) -> str:
    for spec in CLASS_SPECS:
        if spec["label"] == label:
            return spec["display"]
    return label


st.title("Vehicle Classification with Bayesian Classifier")
st.caption("Upload an image of bike, car, or motorcycle. The model extracts structural and color features for prediction.")

if not DATASET_ROOT.exists():
    st.error(f"Dataset folder not found: {DATASET_ROOT}")
    st.stop()

try:
    with st.spinner("Loading dataset and training classifier..."):
        # Nhận thêm biến scaler từ hàm cache
        df, classifier, scaler, test_accuracy, report, cm, class_labels = load_training_data()
except Exception as exc:
    st.error("The app could not start because model initialization failed.")
    st.exception(exc)
    st.stop()

left, right = st.columns([1.05, 0.95])

with left:
    st.subheader("Upload Image")
    uploaded = st.file_uploader("Choose a vehicle image", type=["jpg", "jpeg", "png", "bmp"])

    if uploaded is not None:
        uploaded_image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        image = np.array(uploaded_image)
        
        # Trích xuất đặc trưng thô
        features_raw = extract_features(image).reshape(1, -1)
        
        # CỰC KỲ QUAN TRỌNG: Đưa dữ liệu thô qua biến scaler để đồng bộ hệ quy chiếu
        features = scaler.transform(features_raw)
        
        probs = classifier.predict_proba(features)[0]
        pred_index = int(np.argmax(probs))
        pred_label = classifier.class_labels_[pred_index]
        pred_display = get_display_name(pred_label)

        st.image(to_uint8_image(image), caption="Input image", use_container_width=True)
        st.markdown(f"### Predicted label: {pred_display}")
        
        # Chỉ in ra 5 features đầu tiên tượng trưng để giao diện không bị nát
        st.write("Features (Scaled Preview):", np.round(features[0][:5], 4).tolist(), "...")

        result_rows = []
        for label, score in zip(classifier.class_labels_, probs):
            result_rows.append({"Label": get_display_name(label), "Probability": float(score)})
        st.dataframe(result_rows, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar([get_display_name(label) for label in classifier.class_labels_], probs, color=["crimson", "goldenrod", "seagreen"])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Class")
        ax.set_ylabel("Probability")
        ax.set_title("Posterior Probability")
        for i, value in enumerate(probs):
            ax.text(i, value + 0.02, f"{value:.2f}", ha="center")
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("Please upload a vehicle image to get a prediction.")

with right:
    st.subheader("Model Performance")
    st.metric("Test accuracy", f"{test_accuracy:.2%}")

    st.write("Classes:")
    for spec in CLASS_SPECS:
        st.write(f"- {spec['display']} ({spec['label']})")

    st.write("Confusion matrix is generated from the holdout test set and is ready for your report.")
    st.markdown(f"**Test accuracy:** {test_accuracy:.2%}")

    if st.button("Show confusion matrix"):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[get_display_name(label) for label in class_labels])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        disp.plot(cmap=plt.cm.Blues, values_format="d", ax=ax, colorbar=False)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig, clear_figure=True)

        st.code(
            f"Test accuracy = {test_accuracy:.4f}\n"
            f"Total dataset = {len(df)} images\n"
            f"Test samples (in matrix) = {cm.sum()} images\n"
            f"Classes = {', '.join(get_display_name(label) for label in class_labels)}",
            language="text",
        )
        st.text(report)