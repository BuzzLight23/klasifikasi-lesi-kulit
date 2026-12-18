# Perangkat Lunak Klasifikasi Citra Lesi Kulit HAM10000

Perangkat lunak berbasis Streamlit untuk membandingkan prediksi empat model Swin-Tiny
yang dilatih dengan *loss function* berbeda (Cross-Entropy, Weighted Cross-Entropy,
Focal Loss, dan Class-Balanced Focal Loss). Bobot model yang dipakai adalah hasil
Skenario 2 (konfigurasi acuan, *learning rate* 5e-5, *batch size* 32) dengan *seed* 42.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `app.py` | Tampilan perangkat lunak (unggah citra, tombol klasifikasi, tiga tab hasil) |
| `inti.py` | Praproses citra, pemuatan model, dan prediksi (dipakai bersama oleh `app.py` dan `uji_konsistensi.py`) |
| `uji_konsistensi.py` | Pengujian KN-01: membandingkan probabilitas perangkat lunak dengan `test_preds.npz` dari notebook |
| `requirements.txt` | Daftar pustaka Python (torch versi CPU) |
| `.gitignore` | Mencegah berkas bobot `.pt` ikut terunggah ke GitHub |
| `model/` | Tempat empat berkas bobot model |

## 1. Menyiapkan bobot model dari Kaggle

Unduh berkas `best.pt` dari keluaran notebook Skenario 2 (folder `hasil_V2`), lalu
salin dan ganti namanya seperti berikut.

| Dari Kaggle | Simpan sebagai |
|---|---|
| `hasil_V2/ce_s42/best.pt` | `model/ce.pt` |
| `hasil_V2/wce_s42/best.pt` | `model/wce.pt` |
| `hasil_V2/focal_s42/best.pt` | `model/focal.pt` |
| `hasil_V2/cb_focal_s42/best.pt` | `model/cb_focal.pt` |

Berkas `best.pt` tidak ikut di dalam zip hasil, jadi unduh langsung dari tab *Output*
notebook di Kaggle. Pemuat model sudah menangani beberapa format penyimpanan
(state_dict langsung, dibungkus kunci `model`/`state_dict`, atau berawalan `module.`).

## 2. Menjalankan perangkat lunak

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Peramban akan terbuka di `http://localhost:8501`. Perangkat lunak berjalan di CPU,
GPU tidak diperlukan. Pemuatan keempat model terjadi satu kali saat klasifikasi
pertama, sehingga klik pertama sedikit lebih lama.

## 3. Pengujian konsistensi praproses (KN-01)

Siapkan folder citra HAM10000, folder `hasil_V2` (berisi `*_s42/test_preds.npz`),
dan salah satu dari berkas berikut:
- `test.csv` dari folder `_data` notebook, atau
- `HAM10000_metadata.csv` (pembagian data uji dibuat ulang persis seperti notebook).

```bash
python uji_konsistensi.py --citra "D:/HAM10000" --hasil "D:/hasil_V2" --metadata "D:/HAM10000/HAM10000_metadata.csv"
```

Tambahkan `--batas 100` untuk memeriksa sebagian citra saja. Pengujian dinyatakan
sesuai apabila kelas prediksi sama 100% dan selisih probabilitas terbesar tidak
melebihi 0,02.

## 4. Deploy ke Streamlit Community Cloud

Berkas bobot tidak disimpan di GitHub karena ukurannya lebih dari 100 MB per berkas.
Bobot disimpan di Hugging Face, lalu diunduh otomatis saat perangkat lunak pertama kali
memuat model.

1. Unggah `ce.pt`, `wce.pt`, `focal.pt`, dan `cb_focal.pt` ke satu *model repository*
   Hugging Face (misalnya `namapengguna/swin-tiny-ham10000`).
2. Unggah isi folder ini (tanpa berkas `.pt`) ke *repository* GitHub.
3. Di share.streamlit.io, buat aplikasi dari *repository* tersebut dengan *main file* `app.py`.
4. Di *Advanced settings*, pilih Python 3.12 dan isi *Secrets*:
   ```toml
   HF_REPO_ID = "namapengguna/swin-tiny-ham10000"
   ```
   Jika *repository* Hugging Face dibuat *private*, tambahkan juga `HF_TOKEN = "hf_..."`.

Saat dijalankan di laptop tanpa pengaturan `HF_REPO_ID`, perangkat lunak tetap membaca
bobot dari folder `model/` seperti biasa.
