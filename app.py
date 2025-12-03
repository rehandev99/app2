import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import os

# -------------------------------
# 1. Load Dataset Awal (heart.csv)
# -------------------------------
df = pd.read_csv("heart.csv")

# Normalisasi untuk similarity dataset utama
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df.drop(columns=["target"]))

# -------------------------------
# 2. Mapping Kategori (Teks → Angka)
# -------------------------------
mapping_sex = {"Perempuan": 0, "Laki-Laki": 1}

mapping_cp = {
    "Typical Angina": 0,
    "Atypical Angina": 1,
    "Non-Anginal Pain": 2,
    "Asymptomatic": 3
}

mapping_fbs = {"< 120 mg/dl": 0, "≥ 120 mg/dl": 1}

mapping_restecg = {
    "Normal": 0,
    "ST-T Abnormal": 1,
    "Left Ventricular Hypertrophy": 2
}

mapping_exang = {"Tidak": 0, "Ya": 1}

mapping_slope = {"Upsloping": 0, "Flat": 1, "Downsloping": 2}

mapping_thal = {
    "Normal": 1,
    "Fixed Defect": 2,
    "Reversible Defect": 3
}

# -------------------------------
# 3. UI
# -------------------------------
st.title("🩺 Sistem Diagnosa Penyakit Jantung Berbasis Kasus (CBR-HeartCare)")

col1, col2 = st.columns(2)

with col1:
    usia = st.number_input("Usia", 20, 100)
    jenis_kelamin = st.selectbox("Jenis Kelamin", list(mapping_sex.keys()))
    tipe_nyeri = st.selectbox("Tipe Nyeri Dada", list(mapping_cp.keys()))
    tekanan_darah = st.number_input("Tekanan Darah Istirahat (trestbps)", 80, 200)
    gula_puasa = st.selectbox("Gula Darah Puasa", list(mapping_fbs.keys()))
    kolesterol = st.number_input("Kolesterol", 100, 600)

with col2:
    restecg = st.selectbox("Hasil EKG Istirahat", list(mapping_restecg.keys()))
    detak_jantung_maks = st.number_input("Detak Jantung Maks (thalach)", 60, 220)
    exang = st.selectbox("Nyeri Dada Saat Olahraga (exang)", list(mapping_exang.keys()))
    oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, step=0.1)
    slope = st.selectbox("Slope ST Segment", list(mapping_slope.keys()))
    ca = st.number_input("Jumlah Pembuluh (ca)", 0, 4)
    thal = st.selectbox("Thalassemia (thal)", list(mapping_thal.keys()))

# -------------------------------
# 4. Convert Input ke Angka
# -------------------------------
input_user = pd.DataFrame([{
    "age": usia,
    "sex": mapping_sex[jenis_kelamin],
    "cp": mapping_cp[tipe_nyeri],
    "trestbps": tekanan_darah,
    "chol": kolesterol,
    "fbs": mapping_fbs[gula_puasa],
    "restecg": mapping_restecg[restecg],
    "thalach": detak_jantung_maks,
    "exang": mapping_exang[exang],
    "oldpeak": oldpeak,
    "slope": mapping_slope[slope],
    "ca": ca,
    "thal": mapping_thal[thal]
}])

input_scaled = scaler.transform(input_user)

# -------------------------------
# 5. Hitung Similarity (Cosine)
# -------------------------------
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarity_scores = []
for i in range(len(df)):
    similarity_scores.append(cosine_similarity(input_scaled[0], df_scaled[i]))

df["similarity"] = similarity_scores

# 5 kasus paling mirip dari dataset utama
top5_main = df.sort_values(by="similarity", ascending=False).head(5).reset_index(drop=True)

# -------------------------------
# 6. Diagnosa
# -------------------------------
st.header("📌 Hasil Diagnosa CBR")

if st.button("Diagnosa Sekarang"):

    st.session_state.input_user = input_user

    # Ambil kasus paling mirip (rank 1)
    top_case = top5_main.iloc[0]
    st.session_state.top_case = top_case

    sim_percent = round(top_case["similarity"] * 100, 2)
    hasil = "POSITIF Penyakit Jantung" if top_case["target"] == 1 else "NEGATIF Penyakit Jantung"

    st.subheader("Kasus Paling Mirip (Dataset Utama)")
    st.write(f"**Kemiripan:** {sim_percent}%")
    st.write(f"**Prediksi:** {hasil}")
    st.dataframe(top_case.to_frame().T)

    # ---------------------------
    # Tampilkan 5 kasus mirip
    # ---------------------------
    st.write("### 🏅 **5 Kasus Paling Mirip dari Dataset Utama**")
    st.dataframe(top5_main)

# -------------------------------
# 7. Simpan ke Riwayat
# -------------------------------
if "top_case" in st.session_state:

    if st.button("Simpan Kasus Ini"):

        new_case = st.session_state.input_user.copy()
        new_case["target"] = st.session_state.top_case["target"]

        save_file = "cases_saved.csv"

        # Jika file belum ada atau kosong
        if not os.path.exists(save_file) or os.path.getsize(save_file) == 0:
            new_case.to_csv(save_file, index=False)
            st.success("Kasus disimpan sebagai file baru (cases_saved.csv).")
        else:
            try:
                df_existing = pd.read_csv(save_file)
            except:
                new_case.to_csv(save_file, index=False)
                st.success("File kosong — berhasil disimpan.")
                st.stop()

            df_new = pd.concat([df_existing, new_case], ignore_index=True)
            df_new.to_csv(save_file, index=False)
            st.success("Kasus berhasil ditambahkan ke riwayat.")

# -------------------------------
# 8. Tampilkan Kasus Mirip dari Riwayat
# -------------------------------
st.header("Detail Kasus yang Mirip dari Riwayat")

if os.path.exists("cases_saved.csv") and os.path.getsize("cases_saved.csv") > 0:

    df_saved = pd.read_csv("cases_saved.csv")

    # Hitung similarity terhadap riwayat
    saved_scaled = scaler.transform(df_saved.drop(columns=["target"]))

    sim_saved = []
    for i in range(len(df_saved)):
        sim_saved.append(cosine_similarity(input_scaled[0], saved_scaled[i]))

    df_saved["similarity"] = sim_saved

    # Ambil 3 teratas
    top3_saved = df_saved.sort_values("similarity", ascending=False).head(3).reset_index(drop=True)

    st.subheader("3 Kasus Mirip dari Riwayat")

    for i in range(len(top3_saved)):
        st.markdown(f"## 🩻 Kasus {i+1}")

        sim = round(top3_saved.iloc[i]["similarity"] * 100, 2)
        pred = "POSITIF Penyakit Jantung" if top3_saved.iloc[i]["target"] == 1 else "NEGATIF Penyakit Jantung"

        st.write(f"**Kemiripan:** {sim}%")
        st.write(f"**Prediksi:** {pred}")

        st.dataframe(top3_saved.iloc[i].to_frame().T)

else:
    st.info("Belum ada riwayat kasus yang disimpan.")
