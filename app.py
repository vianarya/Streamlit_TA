import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# =====================================================================
# KONFIGURASI (sama dengan notebook Colab)
# =====================================================================
st.set_page_config(page_title="Deteksi Penyakit Mata Fundus", page_icon="👁️", layout="wide")

IMG_SIZE = (224, 224)
MODEL_PATH = "model_efficientnetb0_fundus.keras"   # taruh satu folder dengan app.py
KELAS = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]   # urutan = class_indices Colab
NAMA = ["Katarak", "Diabetic Retinopathy", "Glaukoma", "Normal"]
BATAS_YAKIN = 0.60   # di bawah ini, hasil ditandai "kurang yakin"

# =====================================================================
# DATA HASIL PENELITIAN (dari output Colab)
# =====================================================================
HASIL_TUNING = pd.DataFrame({
    "Learning Rate": ["1e-4", "5e-5", "1e-5"],
    "Val Accuracy": [0.8910, 0.8839, 0.8626],
    "Val Loss": [0.3194, 0.3514, 0.4350],
    "Epoch Berjalan": [17, 20, 34],
})

PEMBAGIAN_DATA = pd.DataFrame({
    "Latih": [830, 878, 806, 859],
    "Validasi": [104, 110, 100, 108],
    "Uji": [104, 110, 101, 107],
}, index=NAMA)
PEMBAGIAN_DATA["Total"] = PEMBAGIAN_DATA.sum(axis=1)
PEMBAGIAN_DATA.loc["Total"] = PEMBAGIAN_DATA.sum()

REPORT = pd.DataFrame({
    "Precision": [0.9429, 0.9811, 0.9286, 0.8031],
    "Recall": [0.9519, 0.9455, 0.7723, 0.9533],
    "F1-Score": [0.9474, 0.9630, 0.8432, 0.8718],
    "Support": [104, 110, 101, 107],
}, index=NAMA)

# Confusion matrix data uji (baris = aktual, kolom = prediksi), urutan = NAMA
CM = np.array([
    [99, 0, 2, 3],
    [0, 104, 2, 4],
    [4, 1, 78, 18],
    [2, 1, 2, 102],
])
AKURASI_UJI = 0.9076


# =====================================================================
# MODEL & PREDIKSI
# =====================================================================
@st.cache_resource(show_spinner="Memuat model...")
def load_model(path):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def preprocess(img: Image.Image) -> np.ndarray:
    # Sama dengan Colab: RGB, 224x224, piksel 0-255 (RESCALE_255 = False).
    # EfficientNetB0 sudah punya rescaling bawaan, jadi JANGAN dibagi 255.
    # Interpolasi NEAREST mengikuti default flow_from_dataframe saat training.
    img = img.convert("RGB").resize(IMG_SIZE, Image.NEAREST)
    return np.array(img, dtype="float32")[None]


def prediksi(model, img: Image.Image) -> np.ndarray:
    return model.predict(preprocess(img), verbose=0)[0]


def plot_confusion_matrix():
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(CM, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(NAMA, rotation=30, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels(NAMA)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, CM[i, j], ha="center", va="center",
                    color="white" if CM[i, j] > CM.max() / 2 else "black")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title("Confusion Matrix (Data Uji)")
    fig.tight_layout()
    return fig


# =====================================================================
# SIDEBAR
# =====================================================================
with st.sidebar:
    st.header("Tentang Sistem")
    st.markdown(
        "- **Model:** EfficientNetB0 (transfer learning)\n"
        "- **Citra:** fundus retina, 224×224\n"
        "- **Kelas:** Katarak, Diabetic Retinopathy, Glaukoma, Normal\n"
        "- **Fine-tuning:** 20 lapisan akhir, lr 1e-4\n"
        f"- **Akurasi data uji:** {AKURASI_UJI*100:.2f}%"
    )
    st.warning(
        "Aplikasi ini hanya untuk keperluan penelitian dan edukasi. "
        "Bukan alat diagnosis medis."
    )

st.title("Deteksi Penyakit Mata dari Citra Fundus")
st.caption("Implementasi EfficientNetB0 untuk klasifikasi Katarak, Diabetic Retinopathy, Glaukoma, dan Normal")

tab_prediksi, tab_hasil, tab_metode = st.tabs(["Prediksi", "Hasil Penelitian", "Metode"])

# =====================================================================
# TAB 1: PREDIKSI
# =====================================================================
with tab_prediksi:
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"File model `{MODEL_PATH}` tidak ditemukan. Unduh dari Colab (sel terakhir) "
            "lalu taruh satu folder dengan `app.py`."
        )
        st.stop()

    model = load_model(MODEL_PATH)

    files = st.file_uploader(
        "Unggah citra fundus (JPG/PNG), boleh lebih dari satu",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True,
    )

    if not files:
        st.info("Belum ada citra. Unggah citra fundus untuk melihat prediksi.")

    ringkasan = []
    for f in files:
        img = Image.open(f)
        probs = prediksi(model, img)
        idx = int(np.argmax(probs))
        yakin = float(probs[idx])
        ringkasan.append({"File": f.name, "Prediksi": NAMA[idx], "Keyakinan (%)": round(yakin * 100, 2)})

        st.divider()
        col1, col2 = st.columns([1, 1.2])
        with col1:
            st.image(img, caption=f.name, use_container_width=True)
        with col2:
            st.subheader(f"Hasil: {NAMA[idx]}")
            st.metric("Keyakinan model", f"{yakin*100:.1f}%")
            if yakin < BATAS_YAKIN:
                st.warning("Keyakinan rendah. Hasil ini kurang dapat diandalkan.")
            if NAMA[idx] == "Normal":
                st.caption("Catatan: pada data uji, sebagian citra glaukoma salah dikenali sebagai Normal.")
            dist = pd.DataFrame({"Kelas": NAMA, "Probabilitas (%)": np.round(probs * 100, 2)})
            st.bar_chart(dist.set_index("Kelas"))
            st.dataframe(dist, hide_index=True, use_container_width=True)

    if len(ringkasan) > 1:
        st.divider()
        st.subheader("Ringkasan semua citra")
        df_ring = pd.DataFrame(ringkasan)
        st.dataframe(df_ring, hide_index=True, use_container_width=True)
        st.download_button("Unduh hasil (CSV)", df_ring.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_prediksi.csv", mime="text/csv")

# =====================================================================
# TAB 2: HASIL PENELITIAN
# =====================================================================
with tab_hasil:
    st.subheader("Pembagian Dataset")
    st.dataframe(PEMBAGIAN_DATA, use_container_width=True)

    st.subheader("Tuning Learning Rate (Fine-tuning)")
    st.dataframe(HASIL_TUNING, hide_index=True, use_container_width=True)
    st.success("Learning rate terbaik: **1e-4** (val accuracy tertinggi, val loss terendah)")

    st.subheader(f"Evaluasi Data Uji (akurasi {AKURASI_UJI*100:.2f}%)")
    col1, col2 = st.columns([1.1, 1])
    with col1:
        st.dataframe(REPORT.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}),
                     use_container_width=True)
        st.markdown(
            "**Temuan utama:** recall Glaukoma paling rendah (0,7723). "
            "Sebanyak 18 dari 101 citra glaukoma salah diprediksi sebagai Normal."
        )
    with col2:
        st.pyplot(plot_confusion_matrix())

# =====================================================================
# TAB 3: METODE
# =====================================================================
with tab_metode:
    st.subheader("Alur Pelatihan")
    st.markdown(
        """
1. **Dataset:** 4.217 citra fundus, 4 kelas, dibagi 80% latih / 10% validasi / 10% uji (stratified, seed 42).
2. **Augmentasi (data latih saja):** rotasi 20°, flip horizontal, geser 10%, zoom 20%, shear 10°, brightness 0,8–1,2.
3. **Tahap 1:** backbone EfficientNetB0 dibekukan, Adam lr 1e-3, early stopping (patience 5, monitor val_loss).
4. **Tahap 2 (fine-tuning):** 20 lapisan akhir backbone dibuka (lapisan BatchNormalization tetap beku),
   kandidat learning rate 1e-4, 5e-5, 1e-5.
5. **Pemilihan model:** learning rate dengan val accuracy tertinggi, lalu dievaluasi pada data uji.
        """
    )
    st.subheader("Arsitektur")
    st.code(
        "EfficientNetB0 (ImageNet, include_top=False)\n"
        "  -> GlobalAveragePooling2D\n"
        "  -> Dropout(0.2)\n"
        "  -> Dense(4, softmax)",
        language="text",
    )
