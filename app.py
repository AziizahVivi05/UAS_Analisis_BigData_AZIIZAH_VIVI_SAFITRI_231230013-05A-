from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Konfigurasi halaman (wajib dipanggil paling awal sebelum perintah st lainnya)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Spesies Ikan Air Tawar | MobileNetV2",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Path artefak berbasis lokasi file app.py (aman dari perbedaan working dir)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
PLOTS_DIR = MODEL_DIR / "plots"

MODEL_PATH = MODEL_DIR / "best_mobilenetv2.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_CSV_PATH = MODEL_DIR / "classification_report.csv"
DATASET_CSV_PATH = MODEL_DIR / "dataset_summary.csv"
NORMALIZED_CSV_PATH = MODEL_DIR / "dataset_normalized.csv"
NORMALIZATION_PLOT_NAME = "07b_distribusi_piksel_normalisasi.png"

DEFAULT_IMG_SIZE = (224, 224)  # (height, width)

# Daftar katalog grafik resmi dari notebook revisi + grafik normalisasi 07b
PLOT_CATALOG: list[tuple[str, str, str, str]] = [
    ("01_distribusi_kelas_bar.png", "EDA & Dataset", "Distribusi Jumlah Gambar per Spesies", "Perbandingan jumlah citra pada setiap kelas ikan (bar chart)."),
    ("02_proporsi_kelas_donut.png", "EDA & Dataset", "Proporsi Persentase per Spesies", "Persentase kontribusi masing-masing kelas terhadap total dataset."),
    ("03_sebaran_resolusi.png", "EDA & Dataset", "Sebaran Resolusi Asli Gambar", "Distribusi lebar vs tinggi piksel asli dibandingkan ukuran target MobileNetV2."),
    ("04_distribusi_rasio_aspek.png", "EDA & Dataset", "Distribusi Rasio Aspek Gambar", "Sebaran rasio lebar/tinggi citra sebelum di-resize ke ukuran input MobileNetV2."),
    ("05_contoh_citra_per_kelas.png", "EDA & Dataset", "Contoh Citra per Kelas", "Sampel representatif gambar ikan dari masing-masing spesies."),
    ("06_contoh_augmentasi.png", "EDA & Dataset", "Efek Augmentasi Data", "Contoh transformasi augmentasi yang digunakan selama pelatihan."),
    ("07_distribusi_split_data.png", "EDA & Dataset", "Distribusi Split Train / Val / Test", "Proporsi stratified split 70:15:15 di setiap kelas ikan."),
    (NORMALIZATION_PLOT_NAME, "EDA & Dataset", "Distribusi Piksel Sebelum & Sesudah Normalisasi", "Perbandingan histogram nilai piksel citra sampel sebelum [0, 255] dan sesudah preprocess_input MobileNetV2 [-1, 1] (skala logaritmik)."),
    ("08_komposisi_parameter_model.png", "Arsitektur & Training", "Komposisi Parameter Model", "Perbandingan parameter trainable (head) vs non-trainable (backbone) pada tahap head training."),
    ("09_kurva_accuracy.png", "Arsitektur & Training", "Kurva Training & Validation Accuracy", "Perkembangan akurasi selama tahap head training dan fine-tuning."),
    ("10_kurva_loss.png", "Arsitektur & Training", "Kurva Training & Validation Loss", "Perkembangan loss selama tahap head training dan fine-tuning."),
    ("11_learning_rate_schedule.png", "Arsitektur & Training", "Jadwal Learning Rate per Epoch", "Perubahan nilai learning rate akibat scheduler / ReduceLROnPlateau."),
    ("12_precision_recall_f1_per_kelas.png", "Evaluasi & Error Analysis", "Precision, Recall, dan F1-Score per Kelas", "Perbandingan performa klasifikasi untuk setiap spesies ikan pada data uji."),
    ("13_kurva_roc_auc.png", "Evaluasi & Error Analysis", "Kurva ROC (One-vs-Rest) & AUC", "Kemampuan diskriminasi model tiap kelas beserta skor AUC."),
    ("14_kurva_precision_recall.png", "Evaluasi & Error Analysis", "Kurva Precision-Recall & AP", "Hubungan precision vs recall dan Average Precision (AP) tiap kelas."),
    ("15_confusion_matrix_jumlah.png", "Evaluasi & Error Analysis", "Confusion Matrix (Jumlah Sampel)", "Jumlah prediksi benar dan salah untuk tiap kelas pada data uji."),
    ("16_confusion_matrix_persentase.png", "Evaluasi & Error Analysis", "Normalized Confusion Matrix (%)", "Persentase prediksi per kelas asli (recall per baris)."),
    ("17_pasangan_kelas_tertukar.png", "Evaluasi & Error Analysis", "Pasangan Kelas Paling Sering Tertukar", "Daftar pasangan kelas asli → prediksi yang paling sering keliru."),
    ("18_contoh_prediksi_acak.png", "Evaluasi & Error Analysis", "Contoh Prediksi Acak (Data Testing)", "Sampel acak hasil prediksi model pada data uji."),
    ("19_contoh_prediksi_salah.png", "Evaluasi & Error Analysis", "Contoh Prediksi Salah (Error Analysis)", "Gambar uji yang salah diklasifikasikan beserta probabilitas kelas asli vs prediksi."),
    ("20_distribusi_confidence.png", "Evaluasi & Error Analysis", "Distribusi Confidence Score", "Perbandingan tingkat keyakinan model pada prediksi benar vs salah."),
    ("21_gradcam_prediksi_benar.png", "Grad-CAM & t-SNE", "Grad-CAM Prediksi Benar", "Area fokus fitur model (heatmap & overlay) pada contoh prediksi yang tepat."),
    ("22_gradcam_prediksi_salah.png", "Grad-CAM & t-SNE", "Grad-CAM Prediksi Salah", "Area fokus fitur model pada contoh gambar yang salah diprediksi."),
    ("23_tsne_ruang_fitur.png", "Grad-CAM & t-SNE", "Proyeksi t-SNE Ruang Fitur", "Visualisasi pengelompokan vektor fitur MobileNetV2 data testing dalam 2 dimensi."),
]

PLOT_CATEGORIES = [
    "Semua",
    "EDA & Dataset",
    "Arsitektur & Training",
    "Evaluasi & Error Analysis",
    "Grad-CAM & t-SNE",
]

PLOT_LOOKUP = {fname: (cat, title, desc) for fname, cat, title, desc in PLOT_CATALOG}


# ---------------------------------------------------------------------------
# Utilitas kompatibilitas Streamlit & Matplotlib (bebas deprecation / crash)
# ---------------------------------------------------------------------------
def _parse_version(version_str: str) -> tuple[int, int]:
    nums = re.findall(r"\d+", version_str or "")
    major = int(nums[0]) if len(nums) > 0 else 0
    minor = int(nums[1]) if len(nums) > 1 else 0
    return major, minor


_ST_VERSION = _parse_version(getattr(st, "__version__", "0.0"))
# Streamlit 1.50+ mendukung width="stretch" secara konsisten pada st.image, st.pyplot, dan st.dataframe.
_USE_WIDTH_STR = _ST_VERSION >= (1, 50)


def _stretch_kwarg() -> dict[str, Any]:
    return {"width": "stretch"} if _USE_WIDTH_STR else {"use_container_width": True}


def _file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def _get_jet_cmap():
    """Kompatibel dengan Matplotlib 3.5 sampai 3.10+ (tanpa ColormapRegistry.get_cmap)."""
    if hasattr(mpl, "colormaps"):
        return mpl.colormaps["jet"]
    return plt.get_cmap("jet")


def _resample_bilinear():
    resampling = getattr(Image, "Resampling", Image)
    return resampling.BILINEAR


def _to_uint8_rgb(arr_01: np.ndarray) -> np.ndarray:
    """Konversi array float [0, 1] menjadi uint8 [0, 255] yang aman untuk st.image."""
    return (np.clip(arr_01, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _fmt_pct(value: Any, decimals: int = 2) -> str:
    try:
        return f"{float(value) * 100:.{decimals}f}%"
    except (TypeError, ValueError):
        return "-"


def _fmt_num(value: Any, decimals: int = 4) -> str:
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "-"


def _pretty_label(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip()


def _parse_img_size(metrics: dict[str, Any]) -> tuple[int, int]:
    raw = metrics.get("image_size")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            h, w = int(raw[0]), int(raw[1])
            if h > 0 and w > 0:
                return (h, w)
        except (TypeError, ValueError):
            pass
    return DEFAULT_IMG_SIZE


# ---------------------------------------------------------------------------
# Styling ringan (kontras aman untuk tema Light maupun Dark Streamlit)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .hero-box {
            padding: 1.25rem 1.45rem;
            border-radius: 12px;
            background: linear-gradient(120deg, #0f172a 0%, #1d4ed8 100%);
            color: #ffffff;
            margin-bottom: 1rem;
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #e2e8f0;
        }
        .pred-card {
            padding: 1rem 1.2rem;
            border-radius: 10px;
            border: 1px solid rgba(59, 130, 246, 0.35);
            border-left: 5px solid #2563eb;
            background-color: rgba(37, 99, 235, 0.08);
            margin-bottom: 0.85rem;
        }
        .pred-card .label-title {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.78;
            margin-bottom: 0.2rem;
        }
        .pred-card .label-value {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0;
        }
        .pred-card .conf-text {
            font-size: 0.98rem;
            margin-top: 0.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pemuatan artefak (cache berbasis mtime agar otomatis segar setelah re-train)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_json_cached(path_str: str, mtime: float) -> Any:
    del mtime
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str, mtime: float, index_col: int | None = 0) -> pd.DataFrame:
    del mtime
    return pd.read_csv(path_str, index_col=index_col)


@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def load_keras_model(path_str: str, mtime: float):
    del mtime
    import tensorflow as tf

    return tf.keras.models.load_model(path_str, compile=False)


def resolve_model_path() -> Path | None:
    if MODEL_PATH.exists():
        return MODEL_PATH
    if MODEL_DIR.exists():
        candidates = sorted(
            p for p in MODEL_DIR.glob("*.keras") if "best_head" not in p.name and "best_fine" not in p.name
        )
        if candidates:
            return candidates[0]
        any_keras = sorted(MODEL_DIR.glob("*.keras"))
        if any_keras:
            return any_keras[0]
    return None


def load_metadata() -> tuple[
    dict[str, Any],
    list[str],
    pd.DataFrame | None,
    pd.DataFrame | None,
    pd.DataFrame | None,
]:
    metrics: dict[str, Any] = {}
    if METRICS_PATH.exists():
        try:
            loaded = load_json_cached(str(METRICS_PATH), _file_mtime(METRICS_PATH))
            if isinstance(loaded, dict):
                metrics = loaded
        except Exception as exc:
            st.warning(f"Gagal membaca `metrics.json`: {exc}")

    class_names: list[str] = []
    if CLASS_NAMES_PATH.exists():
        try:
            raw_classes = load_json_cached(str(CLASS_NAMES_PATH), _file_mtime(CLASS_NAMES_PATH))
            if isinstance(raw_classes, list):
                class_names = [str(c) for c in raw_classes]
            elif isinstance(raw_classes, dict):
                try:
                    class_names = [
                        str(v) for _, v in sorted(raw_classes.items(), key=lambda kv: int(kv[0]))
                    ]
                except ValueError:
                    class_names = [
                        str(k) for k, _ in sorted(raw_classes.items(), key=lambda kv: int(kv[1]))
                    ]
        except Exception as exc:
            st.warning(f"Gagal membaca `class_names.json`: {exc}")
    elif isinstance(metrics.get("classes"), list):
        class_names = [str(c) for c in metrics["classes"]]

    report_df = None
    if REPORT_CSV_PATH.exists():
        try:
            report_df = load_csv_cached(str(REPORT_CSV_PATH), _file_mtime(REPORT_CSV_PATH), index_col=0)
        except Exception as exc:
            st.warning(f"Gagal membaca `classification_report.csv`: {exc}")

    dataset_df = None
    if DATASET_CSV_PATH.exists():
        try:
            dataset_df = load_csv_cached(str(DATASET_CSV_PATH), _file_mtime(DATASET_CSV_PATH), index_col=0)
        except Exception as exc:
            st.warning(f"Gagal membaca `dataset_summary.csv`: {exc}")

    normalized_df = None
    if NORMALIZED_CSV_PATH.exists():
        try:
            # dataset_normalized.csv disimpan dengan index=False sehingga index_col=None
            normalized_df = load_csv_cached(
                str(NORMALIZED_CSV_PATH), _file_mtime(NORMALIZED_CSV_PATH), index_col=None
            )
        except Exception as exc:
            st.warning(f"Gagal membaca `dataset_normalized.csv`: {exc}")

    return metrics, class_names, report_df, dataset_df, normalized_df


# ---------------------------------------------------------------------------
# Preprocessing, prediksi, dan Grad-CAM (identik dengan notebook revisi)
# ---------------------------------------------------------------------------
def to_clean_rgb(pil_img: Image.Image) -> Image.Image:
    """Rapikan orientasi EXIF dan ubah ke RGB (latar transparan ditempel ke putih)."""
    transposed = ImageOps.exif_transpose(pil_img)
    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[3])
        return background
    return transposed.convert("RGB")


def preprocess_pil_image(
    pil_img: Image.Image, img_size: tuple[int, int]
) -> tuple[Image.Image, Image.Image, np.ndarray]:
    """Hasilkan (citra_rgb_asli, citra_resize, batch_preprocessed_mobilenetv2)."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    clean_rgb = to_clean_rgb(pil_img)
    target_wh = (img_size[1], img_size[0])  # PIL memakai urutan (width, height)
    resized = clean_rgb.resize(target_wh, _resample_bilinear())
    arr = np.asarray(resized, dtype=np.float32)
    preprocessed = preprocess_input(arr.copy())  # skala -1 s.d. 1 (di luar graph model)
    batch = np.expand_dims(preprocessed, axis=0)
    return clean_rgb, resized, batch


def find_model_layers_for_gradcam(loaded_model):
    import tensorflow as tf
    from tensorflow.keras import layers

    backbone = None
    gap = None
    dense_layers = []
    for lyr in loaded_model.layers:
        if isinstance(lyr, tf.keras.Model) and "mobilenet" in lyr.name.lower():
            backbone = lyr
        elif isinstance(lyr, layers.GlobalAveragePooling2D):
            gap = lyr
        elif isinstance(lyr, layers.Dense):
            dense_layers.append(lyr)

    if backbone is None or gap is None or not dense_layers:
        raise ValueError(
            "Struktur layer MobileNetV2 / GlobalAveragePooling2D / Dense tidak ditemukan pada model."
        )
    return backbone, gap, dense_layers


def compute_gradcam(
    loaded_model,
    preprocessed_batch: np.ndarray,
    pil_resized: Image.Image,
    pred_index: int | None = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Menghitung heatmap Grad-CAM berbasis logits pre-softmax agar stabil di Keras 3 / TF 2.x."""
    import tensorflow as tf

    backbone, gap, dense_layers = find_model_layers_for_gradcam(loaded_model)
    output_dense = dense_layers[-1]
    intermediate_dense = dense_layers[:-1]
    img_tensor = tf.cast(preprocessed_batch, tf.float32)

    kernel = tf.convert_to_tensor(output_dense.kernel)
    bias = tf.convert_to_tensor(output_dense.bias) if output_dense.use_bias else None

    with tf.GradientTape() as tape:
        conv_outputs = backbone(img_tensor, training=False)
        tape.watch(conv_outputs)
        x = gap(conv_outputs)
        for hidden in intermediate_dense:
            x = hidden(x, training=False)
        logits = tf.matmul(x, kernel)
        if bias is not None:
            logits = logits + bias
        preds = tf.nn.softmax(logits, axis=-1)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = logits[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradien Grad-CAM bernilai None.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0) / tf.maximum(tf.reduce_max(heatmap), 1e-8)
    hm_np = heatmap.numpy()

    orig = np.asarray(pil_resized, dtype=np.float32) / 255.0
    hm_resized = (
        np.asarray(
            Image.fromarray(np.uint8(np.clip(hm_np, 0.0, 1.0) * 255)).resize(
                pil_resized.size, _resample_bilinear()
            ),
            dtype=np.float32,
        )
        / 255.0
    )
    colored = _get_jet_cmap()(hm_resized)[..., :3].astype(np.float32)
    overlay = _to_uint8_rgb((1.0 - alpha) * orig + alpha * colored)
    heatmap_rgb = _to_uint8_rgb(colored)
    return heatmap_rgb, overlay, int(pred_index), float(preds[0, pred_index])


def make_probability_chart(labels: list[str], probs: list[float]):
    """Grafik batang horizontal untuk probabilitas prediksi Top-K."""
    ordered_labels = list(reversed(labels))
    ordered_probs = list(reversed([p * 100.0 for p in probs]))

    fig, ax = plt.subplots(figsize=(6.8, max(2.6, 0.48 * len(ordered_labels) + 0.8)))
    colors = ["#2563EB" if i == len(ordered_probs) - 1 else "#93C5FD" for i in range(len(ordered_probs))]
    bars = ax.barh(ordered_labels, ordered_probs, color=colors, edgecolor="white", height=0.65)
    ax.set_xlim(0, min(115, max(ordered_probs, default=10) * 1.2 + 8))
    ax.set_xlabel("Probabilitas (%)", fontsize=9.5)
    ax.set_title("Distribusi Probabilitas Prediksi Top-K", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, ordered_probs):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.8)

    plt.tight_layout()
    return fig


def make_dataset_bar_chart(dataset_df: pd.DataFrame):
    """Bar chart distribusi jumlah gambar per kelas dari dataset_summary.csv."""
    col = "jumlah_gambar"
    if col not in dataset_df.columns:
        return None
    df_sorted = dataset_df.sort_values(col, ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.34 * len(df_sorted) + 1.0)))
    bars = ax.barh(
        [_pretty_label(str(idx)) for idx in df_sorted.index],
        df_sorted[col].values,
        color="#2563EB",
        edgecolor="white",
    )
    ax.set_xlabel("Jumlah Gambar", fontsize=10)
    ax.set_title("Jumlah Gambar per Spesies Ikan", fontsize=12, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    max_val = float(df_sorted[col].max()) if len(df_sorted) else 1.0
    ax.set_xlim(0, max_val * 1.15)
    for bar, val in zip(bars, df_sorted[col].values):
        ax.text(val + max_val * 0.012, bar.get_y() + bar.get_height() / 2, f"{int(val):,}", va="center", fontsize=8.5)
    plt.tight_layout()
    return fig


def list_saved_plots() -> list[Path]:
    if not PLOTS_DIR.exists():
        return []
    return sorted(PLOTS_DIR.glob("*.png"))


# ---------------------------------------------------------------------------
# Muat metadata & siapkan sidebar
# ---------------------------------------------------------------------------
metrics, class_names, report_df, dataset_df, normalized_df = load_metadata()
img_size = _parse_img_size(metrics)
active_model_path = resolve_model_path()
saved_plots = list_saved_plots()

with st.sidebar:
    import base64
    from pathlib import Path

    _base_dir = Path(__file__).resolve().parent
    _logo_path = next(
        (_base_dir / p for p in ("logo.png", "logo.jpg", "logo.jpeg") if (_base_dir / p).exists()),
        None,
    )
    if _logo_path is not None:
        _mime = "jpeg" if _logo_path.suffix.lower() in {".jpg", ".jpeg"} else "png"
        _b64 = base64.b64encode(_logo_path.read_bytes()).decode("utf-8")
        st.markdown(
            f'<div style="background-color:#ffffff; border-radius:12px; '
            f'padding:14px 16px; text-align:center; margin-bottom:16px;">'
            f'<img src="data:image/{_mime};base64,{_b64}" '
            f'style="max-width:100%; max-height:160px; object-fit:contain;" alt="Logo" />'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background-color:#ffffff; border-radius:12px; '
            'padding:18px 16px; text-align:center; margin-bottom:16px;">'
            '<div style="font-size:38px; line-height:1.1;">🐟</div>'
            '<div style="color:#0f172a; font-weight:700; font-size:18px; margin-top:6px;">'
            'Klasifikasi Ikan</div>'
            '<div style="color:#475569; font-size:11px; letter-spacing:0.5px; margin-top:2px;">'
            'CNN &bull; MobileNetV2</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 🐟 Klasifikasi Ikan Air Tawar")
    _jumlah_kelas = f"{len(class_names)} spesies " if class_names else "spesies "
    st.caption(
        f"Klasifikasi {_jumlah_kelas}ikan air tawar berbasis "
        "Convolutional Neural Network (CNN) MobileNetV2."
    )

    st.divider()

    st.markdown("#### 📌 Cara Penggunaan")
    st.markdown(
        "1. Unggah foto ikan air tawar pada kolom input gambar.\n"
        "2. Tunggu proses klasifikasi selesai secara otomatis.\n"
        "3. Periksa prediksi spesies, skor probabilitas, dan visualisasi **Grad-CAM**."
    )

    st.divider()

    with st.expander("⚙️ Pengaturan Prediksi", expanded=False):
        max_k = max(1, min(15, len(class_names))) if class_names else 5
        default_k = min(5, max_k)
        top_k = st.slider(
            "Jumlah kelas Top-K",
            min_value=1,
            max_value=max_k,
            value=default_k,
            step=1,
        )
        conf_threshold = st.slider(
            "Ambang peringatan keyakinan (%)",
            min_value=10,
            max_value=95,
            value=60,
            step=5,
            help="Jika probabilitas prediksi tertinggi di bawah ambang ini, aplikasi akan memberi peringatan keyakinan rendah.",
        )
        enable_gradcam = st.toggle("Tampilkan Grad-CAM", value=True)
        gradcam_alpha = st.slider(
            "Transparansi overlay Grad-CAM",
            min_value=0.15,
            max_value=0.80,
            value=0.45,
            step=0.05,
            disabled=not enable_gradcam,
        )

    if metrics:
        with st.expander("📊 Ringkasan Model", expanded=False):
            st.caption(f"Model: **{metrics.get('model', 'MobileNetV2 Transfer Learning')}**")
            if metrics.get("best_stage"):
                st.caption(f"Tahap terbaik: **{metrics.get('best_stage')}**")
            st.caption(f"Input: **{img_size[0]}×{img_size[1]} piksel**")
            st.caption(f"Test Accuracy: **{_fmt_pct(metrics.get('test_accuracy'))}**")
            st.caption(f"Macro F1-Score: **{_fmt_pct(metrics.get('macro_f1'))}**")

# ---------------------------------------------------------------------------
# Header utama
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🐟 Klasifikasi Spesies Ikan Air Tawar</h1>
        <p>Dashboard interaktif berbasis <b>MobileNetV2 Transfer Learning</b> dengan visualisasi
        <b>Grad-CAM</b>, statistik normalisasi dataset, metrik evaluasi lengkap, dan galeri grafik hasil pelatihan.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if active_model_path is None:
    st.error(
        "File model (`model/best_mobilenetv2.keras`) belum ditemukan di folder proyek.\n\n"
        "Jalankan seluruh cell pada **`analisis_mobilenetv2_revisi.ipynb`** terlebih dahulu "
        "hingga folder `model/` terisi lengkap (`best_mobilenetv2.keras`, `class_names.json`, "
        "`metrics.json`, file CSV, dan grafik PNG di `model/plots/`), lalu muat ulang halaman ini."
    )

# ---------------------------------------------------------------------------
# Tabs utama
# ---------------------------------------------------------------------------
tab_pred, tab_eval, tab_data, tab_plots = st.tabs(
    [
        "🔎 Prediksi Gambar",
        "📊 Evaluasi Model",
        "🗂️ Ringkasan Dataset",
        f"🖼️ Galeri Visualisasi ({len(saved_plots)})",
    ]
)

# ===========================================================================
# TAB 1: Prediksi Gambar + Grad-CAM
# ===========================================================================
with tab_pred:
    st.subheader("Uji Prediksi Spesies Ikan")
    st.write(
        "Unggah satu foto ikan (`.jpg`, `.jpeg`, `.png`, `.webp`, atau `.bmp`). "
        "Aplikasi akan menjalankan preprocessing **MobileNetV2** (`-1` s.d. `1`), "
        "menampilkan probabilitas **Top-K**, serta memetakan area fokus model dengan **Grad-CAM**."
    )

    uploaded_file = st.file_uploader(
        "Pilih foto ikan untuk diklasifikasikan",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=False,
    )

    if uploaded_file is not None:
        if active_model_path is None:
            st.warning("Tidak dapat memprediksi karena file model `.keras` belum tersedia.")
        else:
            try:
                uploaded_file.seek(0)
                with Image.open(uploaded_file) as pil_raw:
                    pil_raw.load()
                    pil_clean, pil_resized, batch = preprocess_pil_image(pil_raw, img_size)
                orig_w, orig_h = pil_clean.size
            except Exception as exc:
                st.error(f"Gagal membaca gambar yang diunggah: {exc}")
                st.stop()

            try:
                model = load_keras_model(str(active_model_path), _file_mtime(active_model_path))
            except Exception as exc:
                st.error(
                    f"Gagal memuat model `{active_model_path.name}`: {exc}\n\n"
                    "Pastikan versi `tensorflow` di environment Streamlit kompatibel dengan versi saat training."
                )
                st.stop()

            try:
                with st.spinner("Menjalankan prediksi MobileNetV2..."):
                    probs = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float64)
            except Exception as exc:
                st.error(f"Gagal menjalankan prediksi pada model: {exc}")
                st.stop()

            num_outputs = len(probs)
            if not class_names or len(class_names) != num_outputs:
                if class_names and len(class_names) != num_outputs:
                    st.warning(
                        f"Jumlah label di `class_names.json` ({len(class_names)}) tidak sama dengan "
                        f"output model ({num_outputs}). Menggunakan label indeks sementara."
                    )
                labels_active = [f"Kelas_{i}" for i in range(num_outputs)]
            else:
                labels_active = class_names

            top_indices = np.argsort(probs)[::-1]
            pred_idx = int(top_indices[0])
            pred_label = labels_active[pred_idx]
            pred_conf = float(probs[pred_idx]) * 100.0
            safe_pred_label = html.escape(_pretty_label(pred_label))

            col_img, col_res = st.columns([1.0, 1.25], gap="large")
            with col_img:
                st.image(
                    pil_clean,
                    caption=(
                        f"Gambar unggahan: {uploaded_file.name} "
                        f"({orig_w}×{orig_h} px → resize {img_size[1]}×{img_size[0]} px)"
                    ),
                    **_stretch_kwarg(),
                )

            with col_res:
                st.markdown(
                    f"""
                    <div class="pred-card">
                        <div class="label-title">Spesies Diprediksi</div>
                        <p class="label-value">{safe_pred_label}</p>
                        <div class="conf-text">Tingkat keyakinan (Confidence): <b>{pred_conf:.2f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if pred_conf >= conf_threshold:
                    st.success(f"Keyakinan model berada di atas ambang **{conf_threshold}%**.")
                else:
                    st.warning(
                        f"Keyakinan model (**{pred_conf:.2f}%**) berada di bawah ambang **{conf_threshold}%**. "
                        "Pastikan foto jelas, menampilkan satu ikan utuh, dan termasuk spesies yang ada di dataset."
                    )

                k_show = min(top_k, num_outputs)
                k_indices = top_indices[:k_show]
                k_labels = [_pretty_label(labels_active[int(i)]) for i in k_indices]
                k_probs = [float(probs[int(i)]) for i in k_indices]

                fig_prob = make_probability_chart(k_labels, k_probs)
                st.pyplot(fig_prob, **_stretch_kwarg())
                plt.close(fig_prob)

                topk_df = pd.DataFrame(
                    {
                        "Peringkat": list(range(1, k_show + 1)),
                        "Spesies (Label Folder)": [labels_active[int(i)] for i in k_indices],
                        "Probabilitas (%)": [round(float(probs[int(i)]) * 100.0, 2) for i in k_indices],
                    }
                )
                st.dataframe(topk_df, hide_index=True, **_stretch_kwarg())

            if enable_gradcam:
                st.divider()
                st.markdown("### Interpretabilitas Grad-CAM")
                target_options = [int(i) for i in top_indices]
                chosen_idx = st.selectbox(
                    "Pilih kelas target untuk visualisasi Grad-CAM",
                    options=target_options,
                    index=0,
                    format_func=lambda i: f"{_pretty_label(labels_active[i])} ({probs[i]*100:.2f}%)",
                    help="Default menampilkan kelas dengan probabilitas tertinggi. Ganti untuk melihat area fokus bagi kelas kandidat lain.",
                )

                try:
                    with st.spinner("Menghitung heatmap Grad-CAM..."):
                        heatmap_rgb, overlay_rgb, _, gc_prob = compute_gradcam(
                            model,
                            batch,
                            pil_resized,
                            pred_index=chosen_idx,
                            alpha=gradcam_alpha,
                        )
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.image(
                            pil_resized,
                            caption=f"Input Model ({img_size[1]}×{img_size[0]})",
                            **_stretch_kwarg(),
                        )
                    with c2:
                        st.image(
                            heatmap_rgb,
                            caption="Heatmap Grad-CAM (merah = paling berpengaruh)",
                            **_stretch_kwarg(),
                        )
                    with c3:
                        st.image(
                            overlay_rgb,
                            caption=f"Overlay | {_pretty_label(labels_active[chosen_idx])} ({gc_prob*100:.2f}%)",
                            **_stretch_kwarg(),
                        )
                except Exception as exc:
                    st.warning(f"Grad-CAM tidak dapat dibuat untuk model ini: {exc}")
    else:
        st.info("Belum ada foto yang diunggah. Silakan pilih file gambar di atas untuk memulai prediksi.")


# ===========================================================================
# TAB 2: Evaluasi Model
# ===========================================================================
with tab_eval:
    st.subheader("Metrik Evaluasi Data Testing")

    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", _fmt_pct(metrics.get("test_accuracy")))
        m2.metric("Top-3 Accuracy", _fmt_pct(metrics.get("top3_accuracy")))
        m3.metric("Macro F1-Score", _fmt_pct(metrics.get("macro_f1")))
        m4.metric("Weighted F1-Score", _fmt_pct(metrics.get("weighted_f1")))

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("ROC-AUC Macro", _fmt_num(metrics.get("roc_auc_macro")))
        m6.metric("ROC-AUC Micro", _fmt_num(metrics.get("roc_auc_micro")))
        m7.metric("Mean Avg Precision", _fmt_num(metrics.get("mean_average_precision")))
        m8.metric("Test Loss", _fmt_num(metrics.get("test_loss")))

        st.divider()
        st.markdown("### Konfigurasi & Ringkasan Pelatihan")
        cfg_rows = [
            {"Parameter": "Arsitektur Model", "Nilai": str(metrics.get("model", "-"))},
            {"Parameter": "Tahap Model Terbaik", "Nilai": str(metrics.get("best_stage", "-"))},
            {"Parameter": "Ukuran Input Citra", "Nilai": f"{img_size[0]} × {img_size[1]} piksel"},
            {"Parameter": "Jumlah Kelas", "Nilai": _fmt_int(metrics.get("number_of_classes", len(class_names)))},
            {"Parameter": "Total Gambar", "Nilai": _fmt_int(metrics.get("total_images"))},
            {
                "Parameter": "Data Training / Validation / Testing",
                "Nilai": (
                    f"{_fmt_int(metrics.get('train_images'))} / "
                    f"{_fmt_int(metrics.get('validation_images'))} / "
                    f"{_fmt_int(metrics.get('test_images'))}"
                ),
            },
            {"Parameter": "Penggunaan Class Weight", "Nilai": "Ya" if metrics.get("use_class_weight") else "Tidak"},
            {"Parameter": "Epoch Head Training", "Nilai": _fmt_int(metrics.get("epochs_head_ran"))},
            {"Parameter": "Epoch Fine-Tuning", "Nilai": _fmt_int(metrics.get("epochs_fine_ran"))},
        ]
        st.dataframe(pd.DataFrame(cfg_rows), hide_index=True, **_stretch_kwarg())
    else:
        st.info("File `model/metrics.json` belum ditemukan. Jalankan notebook hingga bagian penyimpanan artefak.")

    st.divider()
    st.markdown("### Classification Report per Kelas")
    if report_df is not None:
        view_mode = st.radio(
            "Tampilkan baris:",
            options=["Hanya per kelas", "Semua baris (termasuk avg & accuracy)"],
            horizontal=True,
        )
        display_df = report_df.copy()
        if view_mode == "Hanya per kelas":
            summary_keys = {"accuracy", "macro avg", "weighted avg"}
            display_df = display_df.loc[[idx for idx in display_df.index if str(idx) not in summary_keys]]

        col_cfg = {}
        for col in ["precision", "recall", "f1-score"]:
            if col in display_df.columns:
                col_cfg[col] = st.column_config.NumberColumn(col, format="%.4f")
        if "support" in display_df.columns:
            col_cfg["support"] = st.column_config.NumberColumn("support", format="%.0f")

        st.dataframe(
            display_df.round(4),
            column_config=col_cfg if col_cfg else None,
            **_stretch_kwarg(),
        )

        st.download_button(
            label="⬇️ Unduh classification_report.csv",
            data=REPORT_CSV_PATH.read_bytes(),
            file_name="classification_report.csv",
            mime="text/csv",
        )
    else:
        st.info("File `model/classification_report.csv` belum ditemukan.")


# ===========================================================================
# TAB 3: Ringkasan Dataset & Hasil Normalisasi
# ===========================================================================
with tab_data:
    st.subheader("Statistik Dataset per Spesies Ikan")

    if dataset_df is not None:
        d1, d2, d3 = st.columns(3)
        d1.metric("Jumlah Spesies", f"{len(dataset_df):,}")
        if "jumlah_gambar" in dataset_df.columns:
            total_imgs = int(dataset_df["jumlah_gambar"].sum())
            min_imgs = int(dataset_df["jumlah_gambar"].min())
            max_imgs = int(dataset_df["jumlah_gambar"].max())
            d2.metric("Total Gambar Valid", f"{total_imgs:,}")
            d3.metric("Rentang per Kelas", f"{min_imgs:,} – {max_imgs:,}")

        fig_ds = make_dataset_bar_chart(dataset_df)
        if fig_ds is not None:
            st.pyplot(fig_ds, **_stretch_kwarg())
            plt.close(fig_ds)

        rename_map = {
            "jumlah_gambar": "Jumlah Gambar",
            "rata_lebar": "Rata-rata Lebar (px)",
            "rata_tinggi": "Rata-rata Tinggi (px)",
            "rata_ukuran_kb": "Rata-rata Ukuran (KB)",
        }
        st.dataframe(
            dataset_df.rename(columns={k: v for k, v in rename_map.items() if k in dataset_df.columns}),
            **_stretch_kwarg(),
        )

        st.download_button(
            label="⬇️ Unduh dataset_summary.csv",
            data=DATASET_CSV_PATH.read_bytes(),
            file_name="dataset_summary.csv",
            mime="text/csv",
        )
    else:
        st.info("File `model/dataset_summary.csv` belum ditemukan.")

    st.divider()
    st.markdown("### Hasil Normalisasi Dataset (`preprocess_input` MobileNetV2)")

    norm_plot_path = PLOTS_DIR / NORMALIZATION_PLOT_NAME
    if norm_plot_path.exists():
        st.image(
            str(norm_plot_path),
            caption=(
                "Perbandingan distribusi piksel sebelum [0, 255] dan sesudah "
                "normalisasi preprocess_input MobileNetV2 [-1, 1] (skala logaritmik)."
            ),
            **_stretch_kwarg(),
        )

    if normalized_df is not None:
        n1, n2, n3 = st.columns(3)
        n1.metric("Total Baris Ternormalisasi", f"{len(normalized_df):,}")
        if {"raw_min", "raw_max"}.issubset(normalized_df.columns):
            raw_min_val = pd.to_numeric(normalized_df["raw_min"], errors="coerce").min()
            raw_max_val = pd.to_numeric(normalized_df["raw_max"], errors="coerce").max()
            if pd.notna(raw_min_val) and pd.notna(raw_max_val):
                n2.metric("Rentang Piksel Asli", f"{raw_min_val:.0f} – {raw_max_val:.0f}")
        if {"norm_min", "norm_max"}.issubset(normalized_df.columns):
            norm_min_val = pd.to_numeric(normalized_df["norm_min"], errors="coerce").min()
            norm_max_val = pd.to_numeric(normalized_df["norm_max"], errors="coerce").max()
            if pd.notna(norm_min_val) and pd.notna(norm_max_val):
                n3.metric("Rentang Setelah Normalisasi", f"{norm_min_val:.2f} – {norm_max_val:.2f}")

        fc1, fc2 = st.columns(2)
        filtered_norm = normalized_df
        with fc1:
            if "subset" in normalized_df.columns:
                subset_opts = ["Semua"] + sorted(normalized_df["subset"].dropna().astype(str).unique().tolist())
                chosen_subset = st.selectbox("Filter subset", options=subset_opts, index=0)
                if chosen_subset != "Semua":
                    filtered_norm = filtered_norm[filtered_norm["subset"].astype(str) == chosen_subset]
        with fc2:
            if "label" in normalized_df.columns:
                label_opts = ["Semua"] + sorted(normalized_df["label"].dropna().astype(str).unique().tolist())
                chosen_label = st.selectbox("Filter spesies", options=label_opts, index=0)
                if chosen_label != "Semua":
                    filtered_norm = filtered_norm[filtered_norm["label"].astype(str) == chosen_label]

        preferred_cols = [
            "label",
            "subset",
            "raw_min",
            "raw_max",
            "raw_mean_r",
            "raw_mean_g",
            "raw_mean_b",
            "norm_min",
            "norm_max",
            "norm_mean_r",
            "norm_mean_g",
            "norm_mean_b",
            "norm_std_all",
            "width_minmax",
            "height_minmax",
            "aspect_ratio_minmax",
            "file_size_kb_minmax",
        ]
        cols_to_show = [c for c in preferred_cols if c in filtered_norm.columns]
        if not cols_to_show:
            cols_to_show = list(filtered_norm.columns)

        if filtered_norm.empty:
            st.info("Tidak ada baris yang cocok dengan filter yang dipilih.")
        else:
            st.caption(
                f"Menampilkan **{min(len(filtered_norm), 200):,}** dari **{len(filtered_norm):,}** "
                "baris hasil filter."
            )
            st.dataframe(filtered_norm[cols_to_show].head(200), hide_index=True, **_stretch_kwarg())

        st.download_button(
            label="⬇️ Unduh dataset_normalized.csv",
            data=NORMALIZED_CSV_PATH.read_bytes(),
            file_name="dataset_normalized.csv",
            mime="text/csv",
        )
    else:
        st.info(
            "File `model/dataset_normalized.csv` (opsional) belum ditemukan. "
            "Jalankan sel ekspor normalisasi di notebook setelah Bagian 7 jika ingin menampilkan "
            "dan mengunduh statistik piksel ternormalisasi langsung di dashboard."
        )

    if class_names:
        with st.expander(f"Lihat daftar {len(class_names)} nama kelas (`class_names.json`)"):
            st.write(", ".join(f"`{c}`" for c in class_names))


# ===========================================================================
# TAB 4: Galeri Visualisasi (grafik PNG dari model/plots/)
# ===========================================================================
with tab_plots:
    st.subheader("Galeri Visualisasi Analisis & Evaluasi")

    if not saved_plots:
        st.info(
            "Belum ada grafik PNG di folder `model/plots/`. "
            "Jalankan seluruh cell di notebook hingga tahap t-SNE agar seluruh grafik tersimpan otomatis."
        )
    else:
        fc1, fc2 = st.columns([1.4, 1.0])
        with fc1:
            selected_cat = st.selectbox("Filter kategori grafik", options=PLOT_CATEGORIES, index=0)
        with fc2:
            grid_cols = st.radio("Tata letak kolom", options=[1, 2], index=1, horizontal=True)

        entries: list[tuple[Path, str, str, str]] = []
        for path in saved_plots:
            cat, title, desc = PLOT_LOOKUP.get(
                path.name,
                ("Lainnya", _pretty_label(path.stem), f"Grafik tersimpan: {path.name}"),
            )
            if selected_cat == "Semua" or cat == selected_cat:
                entries.append((path, cat, title, desc))

        if not entries:
            st.warning(f"Tidak ada file grafik untuk kategori **{selected_cat}**.")
        else:
            st.caption(f"Menampilkan **{len(entries)}** dari **{len(saved_plots)}** grafik tersimpan di `model/plots/`.")

            if grid_cols == 1:
                for path, cat, title, desc in entries:
                    st.markdown(f"**{title}** · `{path.name}`")
                    st.image(str(path), caption=desc, **_stretch_kwarg())
                    st.divider()
            else:
                for i in range(0, len(entries), 2):
                    cols = st.columns(2, gap="medium")
                    for col, (path, cat, title, desc) in zip(cols, entries[i : i + 2]):
                        with col:
                            st.markdown(f"**{title}**")
                            st.caption(f"`{cat}` · `{path.name}`")
                            st.image(str(path), caption=desc, **_stretch_kwarg())