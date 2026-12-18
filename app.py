"""Perangkat lunak klasifikasi citra lesi kulit HAM10000 dengan empat model Swin-Tiny.

Jalankan dengan:  streamlit run app.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st

import inti

st.set_page_config(page_title="Klasifikasi Lesi Kulit HAM10000", layout="centered")

PERINGATAN = ("Hasil klasifikasi perangkat lunak ini bukan diagnosis medis. "
              "Perangkat lunak dibuat untuk keperluan penelitian, dan pemeriksaan lesi kulit tetap "
              "harus dilakukan oleh dokter.")


def nama_kelas(kode: str) -> str:
    return f"{kode} ({inti.KETERANGAN_KELAS[kode][0]})"


def format_angka(nilai: float) -> str:
    return f"{nilai:.3f}".replace(".", ",")


def pengaturan(nama: str) -> str | None:
    """Membaca pengaturan dari Secrets Streamlit Cloud atau variabel lingkungan."""
    try:
        if nama in st.secrets:
            return str(st.secrets[nama])
    except Exception:  # tidak ada berkas secrets saat dijalankan di laptop
        pass
    return os.environ.get(nama)


# Jika diisi, bobot yang belum ada di folder model diunduh dari repository Hugging Face ini.
REPO_HF = pengaturan("HF_REPO_ID")
TOKEN_HF = pengaturan("HF_TOKEN")


@st.cache_resource(show_spinner="Memuat keempat model. Pemuatan pertama bisa memakan waktu beberapa menit...")
def ambil_model():
    return inti.muat_semua_model(repo_hf=REPO_HF, token=TOKEN_HF)


def klasifikasi(citra):
    tensor = inti.praproses(citra)
    hasil = []
    for nama, loss, model in ambil_model():
        probabilitas = inti.prediksi(model, tensor)
        hasil.append({"model": nama, "loss": loss, "prob": probabilitas,
                      "pred": inti.KELAS[int(probabilitas.argmax())]})
    return hasil


def tampilkan_hasil(hasil):
    tab_hasil, tab_grafik, tab_keterangan = st.tabs(
        ["Hasil Prediksi", "Grafik Probabilitas", "Keterangan Kelas"])

    with tab_hasil:
        tabel = pd.DataFrame([{
            "Model": h["model"],
            "Loss function": h["loss"],
            "Kelas prediksi": nama_kelas(h["pred"]),
            "Probabilitas": format_angka(float(h["prob"].max())),
        } for h in hasil])
        st.dataframe(tabel, hide_index=True, width="stretch")
        if len({h["pred"] for h in hasil}) > 1:
            st.info("Keempat model memberikan kelas prediksi yang berbeda. "
                    "Hasil setiap model ditampilkan apa adanya tanpa digabungkan menjadi satu keputusan.")
        st.warning(PERINGATAN, icon="⚠️")

    with tab_grafik:
        st.caption("Batang merah menandai kelas prediksi setiap model.")
        kolom = st.columns(2)
        for i, h in enumerate(hasil):
            data = pd.DataFrame({
                "Kelas": inti.KELAS,
                "Probabilitas": h["prob"].astype(float),
                "Status": ["Kelas prediksi" if k == h["pred"] else "Kelas lain" for k in inti.KELAS],
                "Label": [format_angka(float(p)) for p in h["prob"]],
            })
            dasar = alt.Chart(data, title=alt.Title(f"{h['model']}: {h['loss']}", fontSize=13))
            batang = dasar.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Kelas:N", sort=inti.KELAS, title="Kelas", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), title="Probabilitas",
                        axis=alt.Axis(format=".1f", labelExpr="replace(datum.label, '.', ',')")),
                color=alt.Color("Status:N", legend=None,
                                scale=alt.Scale(domain=["Kelas prediksi", "Kelas lain"],
                                                range=["#C0392B", "#AAB7C4"])),
                tooltip=["Kelas", alt.Tooltip("Label:N", title="Probabilitas")],
            )
            label = dasar.transform_filter(alt.datum.Status == "Kelas prediksi").mark_text(
                dy=-7, fontSize=11, fontWeight="bold", color="#C0392B").encode(
                x=alt.X("Kelas:N", sort=inti.KELAS), y="Probabilitas:Q", text="Label:N")
            grafik = (batang + label).properties(height=240)
            kolom[i % 2].altair_chart(grafik, width="stretch")

    with tab_keterangan:
        st.table(pd.DataFrame([{"Kode": k, "Nama kelas": nama, "Penjelasan": penjelasan}
                               for k, (nama, penjelasan) in inti.KETERANGAN_KELAS.items()]).set_index("Kode"))


# 1. Judul dan 2. peringatan penggunaan
st.title("Klasifikasi Citra Lesi Kulit HAM10000")
st.caption("Perbandingan prediksi empat model Swin-Tiny dengan loss function yang berbeda")
st.warning(PERINGATAN, icon="⚠️")

# 3. Kolom unggah citra
berkas = st.file_uploader("Unggah satu citra lesi kulit", type=["jpg", "jpeg", "png"],
                          help="Format yang didukung: JPG, JPEG, dan PNG.")

if berkas is None:
    st.session_state.pop("hasil", None)
    st.info("Format berkas yang didukung adalah JPG, JPEG, dan PNG.")
    st.stop()

# Hasil lama dihapus ketika pengguna mengganti citra.
if st.session_state.get("id_berkas") != berkas.file_id:
    st.session_state["id_berkas"] = berkas.file_id
    st.session_state.pop("hasil", None)

try:
    citra = inti.baca_citra(berkas.getvalue())
except inti.CitraTidakValid:
    st.error("Berkas tidak dapat dibaca sebagai citra. Silakan pilih berkas citra lain "
             "berformat JPG, JPEG, atau PNG.")
    st.stop()

# 4. Pratinjau citra dan 5. tombol klasifikasi
_, tengah, _ = st.columns([1, 2, 1])
tengah.image(citra, caption=f"Citra yang diunggah ({citra.width} × {citra.height} piksel)",
             width="stretch")

if st.button("Klasifikasikan Citra", type="primary", width="stretch"):
    hilang = [] if REPO_HF else inti.cek_berkas_bobot()
    if hilang:
        st.session_state.pop("hasil", None)
        st.error("Berkas bobot model tidak ditemukan: " + ", ".join(hilang)
                 + ". Salin berkas bobot ke folder model, lalu tekan tombol klasifikasi kembali.")
        st.stop()
    try:
        with st.spinner("Menjalankan keempat model..."):
            st.session_state["hasil"] = klasifikasi(citra)
    except inti.BobotTidakDitemukan as galat:
        st.error("Berkas bobot model tidak ditemukan: " + ", ".join(galat.berkas_hilang) + ".")
        st.stop()
    except Exception as galat:  # bobot rusak atau tidak cocok dengan arsitektur
        st.error(f"Model tidak dapat dijalankan: {galat}")
        st.stop()

# 6 sampai 9. Tab hasil
if "hasil" in st.session_state:
    tampilkan_hasil(st.session_state["hasil"])
