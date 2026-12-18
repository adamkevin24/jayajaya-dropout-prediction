import io
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- konfigurasi
st.set_page_config(
    page_title="Deteksi Dini Dropout | Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "model" / "dropout_model.joblib"

COURSES = {
    "Biofuel Production Technologies": 33,
    "Animation and Multimedia Design": 171,
    "Social Service (kelas malam)": 8014,
    "Agronomy": 9003,
    "Communication Design": 9070,
    "Veterinary Nursing": 9085,
    "Informatics Engineering": 9119,
    "Equinculture": 9130,
    "Management": 9147,
    "Social Service": 9238,
    "Tourism": 9254,
    "Nursing": 9500,
    "Oral Hygiene": 9556,
    "Advertising and Marketing Management": 9670,
    "Journalism and Communication": 9773,
    "Basic Education": 9853,
    "Management (kelas malam)": 9991,
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .risk-card {border-radius: 14px; padding: 1.2rem 1.5rem; color: white;}
    .risk-low  {background: #2a9d8f;}
    .risk-mid  {background: #e9a23b;}
    .risk-high {background: #d1495b;}
    .risk-card h2 {margin: 0; color: white;}
    .risk-card p  {margin: .2rem 0 0 0; font-size: 1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def find_model_file():
    """Cari berkas model di beberapa lokasi agar tahan terhadap perbedaan struktur repositori."""
    base = Path(__file__).parent
    candidates = [
        MODEL_PATH,
        base / "dropout_model.joblib",
        base / "model" / "dropout_model.joblib",
    ]
    for c in candidates:
        if c.exists():
            return c
    found = sorted(base.rglob("*.joblib"))
    return found[0] if found else None


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


_model_file = find_model_file()
if _model_file is None:
    st.error(
        "Berkas model (`dropout_model.joblib`) tidak ditemukan di repositori. "
        "Pastikan folder `model/` beserta isinya sudah diunggah ke GitHub."
    )
    st.write("Isi folder aplikasi:", sorted(p.name for p in Path(__file__).parent.iterdir()))
    st.stop()


bundle = load_bundle(str(_model_file))
model = bundle["model"]
FEATURES = bundle["features"]
THRESHOLD = bundle["threshold"]


def risk_level(p: float):
    if p >= 0.6:
        return "TINGGI", "risk-high", "Segera jadwalkan konseling akademik dan tinjau kondisi finansial mahasiswa."
    if p >= THRESHOLD:
        return "SEDANG", "risk-mid", "Masukkan ke daftar pantauan dan lakukan pendekatan oleh dosen wali."
    return "RENDAH", "risk-low", "Lanjutkan pemantauan rutin tiap semester."


def risk_flags(row: dict):
    """Penjelasan sederhana (rule-based) untuk membantu staf membaca hasil."""
    flags = []
    if row["Tuition_fees_up_to_date"] == 0:
        flags.append("Pembayaran biaya kuliah **menunggak**.")
    if row["Debtor"] == 1:
        flags.append("Mahasiswa tercatat sebagai **debitur**.")
    for sem in ("1st", "2nd"):
        enrolled = row[f"Curricular_units_{sem}_sem_enrolled"]
        approved = row[f"Curricular_units_{sem}_sem_approved"]
        label = "1" if sem == "1st" else "2"
        if enrolled > 0 and approved / enrolled < 0.5:
            flags.append(f"Kurang dari separuh mata kuliah **lulus di semester {label}** ({approved} dari {enrolled}).")
        if enrolled == 0:
            flags.append(f"Tidak ada mata kuliah yang diambil di semester {label}.")
    if row["Age_at_enrollment"] >= 26:
        flags.append("Mendaftar pada **usia lebih dari 25 tahun** (kelompok risiko lebih tinggi).")
    return flags


# ---------------------------------------------------------------- header
st.title("🎓 Deteksi Dini Mahasiswa Berisiko Dropout")
st.caption(
    "Prototype sistem peringatan dini untuk Jaya Jaya Institut. Model: Random Forest "
    f"({len(FEATURES)} fitur, threshold keputusan {THRESHOLD:.2f})."
)

tab_single, tab_batch, tab_about = st.tabs(["Prediksi Satu Mahasiswa", "Prediksi Banyak Mahasiswa (CSV)", "Tentang Model"])

# ---------------------------------------------------------------- tab 1
with tab_single:
    with st.form("form_single"):
        st.subheader("Profil dan keuangan")
        c1, c2, c3 = st.columns(3)
        course_name = c1.selectbox("Program studi", list(COURSES.keys()), index=6)
        age = c2.number_input("Usia saat mendaftar", 16, 70, 20)
        admission = c3.number_input("Nilai masuk (0-200)", 0.0, 200.0, 126.0, step=0.5)
        c4, c5, c6 = st.columns(3)
        prev_grade = c4.number_input("Nilai kualifikasi sebelumnya (0-200)", 0.0, 200.0, 133.0, step=0.5)
        tuition = c5.radio("Biaya kuliah", ["Lunas / up to date", "Menunggak"], horizontal=True)
        debtor = c6.radio("Status utang (debitur)", ["Tidak", "Ya"], horizontal=True)

        st.subheader("Performa akademik")
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**Semester 1**")
            e1 = st.number_input("Mata kuliah diambil", 0, 30, 6, key="e1")
            a1 = st.number_input("Mata kuliah lulus", 0, 30, 5, key="a1")
            ev1 = st.number_input("Jumlah evaluasi (ujian/tugas)", 0, 50, 8, key="ev1")
            g1 = st.number_input("Nilai rata-rata (0-20)", 0.0, 20.0, 12.0, step=0.1, key="g1")
        with s2:
            st.markdown("**Semester 2**")
            e2 = st.number_input("Mata kuliah diambil", 0, 30, 6, key="e2")
            a2 = st.number_input("Mata kuliah lulus", 0, 30, 5, key="a2")
            ev2 = st.number_input("Jumlah evaluasi (ujian/tugas)", 0, 50, 8, key="ev2")
            g2 = st.number_input("Nilai rata-rata (0-20)", 0.0, 20.0, 12.0, step=0.1, key="g2")

        submitted = st.form_submit_button("🔍 Prediksi risiko dropout", type="primary", use_container_width=True)

    if submitted:
        row = {
            "Curricular_units_2nd_sem_approved": a2,
            "Curricular_units_2nd_sem_grade": g2,
            "Curricular_units_2nd_sem_enrolled": e2,
            "Curricular_units_2nd_sem_evaluations": ev2,
            "Curricular_units_1st_sem_approved": a1,
            "Curricular_units_1st_sem_grade": g1,
            "Curricular_units_1st_sem_enrolled": e1,
            "Curricular_units_1st_sem_evaluations": ev1,
            "Tuition_fees_up_to_date": 1 if tuition.startswith("Lunas") else 0,
            "Debtor": 1 if debtor == "Ya" else 0,
            "Age_at_enrollment": age,
            "Admission_grade": admission,
            "Previous_qualification_grade": prev_grade,
            "Course": COURSES[course_name],
        }
        if (e1 > 0 and a1 > e1) or (e2 > 0 and a2 > e2):
            st.warning("Jumlah mata kuliah lulus melebihi jumlah yang diambil. Mata kuliah hasil transfer/kredit "
                       "dapat menyebabkan hal ini, tetapi mohon periksa kembali input Anda.")
        prob = float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
        level, css, advice = risk_level(prob)

        r1, r2 = st.columns([1, 1.4])
        with r1:
            st.markdown(
                f'<div class="risk-card {css}"><p>Risiko dropout</p><h2>{level}</h2>'
                f"<p>Probabilitas: <b>{prob * 100:.1f}%</b></p></div>",
                unsafe_allow_html=True,
            )
            st.progress(min(prob, 1.0))
        with r2:
            st.markdown("**Rekomendasi tindak lanjut**")
            st.write(advice)
            flags = risk_flags(row)
            if flags:
                st.markdown("**Hal yang perlu diperhatikan**")
                for f in flags:
                    st.markdown(f"- {f}")
            else:
                st.markdown("Tidak ada indikator risiko yang menonjol pada data yang dimasukkan.")

# ---------------------------------------------------------------- tab 2
with tab_batch:
    st.subheader("Prediksi massal dari berkas CSV")
    st.write(
        "Unggah berkas CSV berisi mahasiswa dengan kolom berikut (pemisah koma atau titik koma). "
        "Nama kolom sama dengan dataset asli, kolom lain akan diabaikan."
    )
    st.code(", ".join(FEATURES), language="text")

    template = pd.DataFrame([{
        "Curricular_units_2nd_sem_approved": 5, "Curricular_units_2nd_sem_grade": 12.0,
        "Curricular_units_2nd_sem_enrolled": 6, "Curricular_units_2nd_sem_evaluations": 8,
        "Curricular_units_1st_sem_approved": 5, "Curricular_units_1st_sem_grade": 12.0,
        "Curricular_units_1st_sem_enrolled": 6, "Curricular_units_1st_sem_evaluations": 8,
        "Tuition_fees_up_to_date": 1, "Debtor": 0, "Age_at_enrollment": 20,
        "Admission_grade": 126.0, "Previous_qualification_grade": 133.0, "Course": 9119,
    }])
    st.download_button("⬇️ Unduh templat CSV", template.to_csv(index=False), "template_mahasiswa.csv", "text/csv")

    up = st.file_uploader("Unggah CSV", type="csv")
    if up is not None:
        raw = up.getvalue().decode("utf-8-sig")
        sep = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
        data = pd.read_csv(io.StringIO(raw), sep=sep)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(missing))
        else:
            probs = model.predict_proba(data[FEATURES])[:, 1]
            out = data.copy()
            out["Probabilitas_dropout"] = (probs * 100).round(1)
            out["Tingkat_risiko"] = [risk_level(p)[0] for p in probs]

            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah mahasiswa", len(out))
            m2.metric("Risiko tinggi", int((out["Tingkat_risiko"] == "TINGGI").sum()))
            m3.metric("Risiko sedang", int((out["Tingkat_risiko"] == "SEDANG").sum()))

            st.dataframe(
                out.sort_values("Probabilitas_dropout", ascending=False),
                use_container_width=True, hide_index=True,
            )
            st.download_button("⬇️ Unduh hasil prediksi", out.to_csv(index=False),
                               "hasil_prediksi_dropout.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab_about:
    st.subheader("Tentang model")
    st.markdown(
        f"""
- **Tujuan:** memprediksi apakah seorang mahasiswa berisiko *dropout* berdasarkan performa akademik
  dua semester pertama, kondisi finansial, dan profil pendaftaran.
- **Algoritma:** Random Forest (class weight *balanced*) dengan {len(FEATURES)} fitur terpilih.
- **Threshold:** mahasiswa ditandai berisiko jika probabilitas dropout ≥ **{THRESHOLD:.2f}**.
  Risiko *tinggi* jika probabilitas ≥ 0,60.
- **Performa pada data uji:** ROC-AUC ≈ 0,925, recall dropout ≈ 0,85, precision ≈ 0,75.
- **Data:** *students' performance* (4.424 mahasiswa) dari Dicoding.

**Catatan penggunaan.** Hasil prediksi adalah alat bantu untuk memprioritaskan bimbingan, bukan
keputusan final. Selalu kombinasikan dengan pertimbangan dosen wali dan staf akademik.
        """
    )
    st.markdown("**Fitur yang digunakan**")
    st.write(", ".join(FEATURES))
