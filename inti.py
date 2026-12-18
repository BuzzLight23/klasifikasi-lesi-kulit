"""Bagian inti perangkat lunak: daftar kelas, praproses citra, pemuatan model, dan prediksi.

Berkas ini dipakai oleh app.py (antarmuka Streamlit) dan uji_konsistensi.py (pengujian KN-01),
sehingga praproses dan model yang diuji sama persis dengan yang dijalankan di antarmuka.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, UnidentifiedImageError

# Urutan kelas sama dengan urutan pada notebook pelatihan (CFG.classes).
KELAS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Keterangan kelas sesuai Tabel II-1.
KETERANGAN_KELAS = {
    "akiec": ("Keratosis aktinik dan karsinoma intraepitel",
              "Varian non-invasif karsinoma sel skuamosa yang berpotensi menjadi invasif"),
    "bcc": ("Karsinoma sel basal",
            "Kanker epitel yang jarang menyebar tetapi tumbuh merusak jaringan jika tidak ditangani"),
    "bkl": ("Lesi menyerupai keratosis jinak",
            "Kelompok keratosis jinak, antara lain keratosis seboroik dan lentigo solaris"),
    "df": ("Dermatofibroma", "Lesi jinak pada kulit"),
    "mel": ("Melanoma", "Neoplasma ganas yang berasal dari melanosit"),
    "nv": ("Nevus melanositik", "Neoplasma jinak dari melanosit"),
    "vasc": ("Lesi vaskular", "Lesi pembuluh darah, mulai dari angioma ceri hingga angiokeratoma"),
}

# Model dan berkas bobot sesuai Tabel IV-4.
FOLDER_MODEL = Path(__file__).resolve().parent / "model"
DAFTAR_MODEL = [
    ("Model 1", "Cross-Entropy", "ce.pt"),
    ("Model 2", "Weighted Cross-Entropy", "wce.pt"),
    ("Model 3", "Focal Loss", "focal.pt"),
    ("Model 4", "Class-Balanced Focal Loss", "cb_focal.pt"),
]

# Konfigurasi praproses dan arsitektur sesuai notebook pelatihan (Tabel III-3).
UKURAN_CITRA = 224
RATA_RATA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SIMPANGAN_BAKU = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NAMA_ARSITEKTUR = "swin_tiny_patch4_window7_224"


class CitraTidakValid(Exception):
    """Berkas yang diunggah tidak dapat dibaca sebagai citra."""


class BobotTidakDitemukan(Exception):
    """Satu atau lebih berkas bobot model tidak ada di folder model."""

    def __init__(self, berkas_hilang: list[str]):
        self.berkas_hilang = berkas_hilang
        super().__init__(", ".join(berkas_hilang))


def baca_citra(data: bytes) -> Image.Image:
    """Membaca isi berkas sebagai citra RGB. Citra hanya berada di memori dan tidak disimpan."""
    try:
        with Image.open(io.BytesIO(data)) as citra:
            citra.load()
            return citra.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as galat:
        raise CitraTidakValid(str(galat)) from galat


def praproses(citra: Image.Image) -> torch.Tensor:
    """Ubah ukuran menjadi 224 x 224 piksel (bicubic, tanpa pemotongan), bagi 255, lalu normalisasi ImageNet."""
    citra = citra.convert("RGB").resize((UKURAN_CITRA, UKURAN_CITRA), Image.BICUBIC)
    larik = np.asarray(citra, dtype=np.float32) / 255.0
    larik = (larik - RATA_RATA) / SIMPANGAN_BAKU
    return torch.from_numpy(larik.transpose(2, 0, 1)).unsqueeze(0)


def cek_berkas_bobot(folder: Path = FOLDER_MODEL) -> list[str]:
    """Mengembalikan daftar berkas bobot yang tidak ditemukan."""
    return [f"model/{berkas}" for _, _, berkas in DAFTAR_MODEL if not (folder / berkas).is_file()]


def _ambil_state_dict(isi) -> dict:
    """Menerima state_dict langsung atau kamus checkpoint yang membungkus state_dict."""
    if isinstance(isi, dict):
        for kunci in ("model", "state_dict", "model_state_dict", "model_state", "net"):
            if kunci in isi and isinstance(isi[kunci], dict):
                isi = isi[kunci]
                break
    if not isinstance(isi, dict):
        raise ValueError("isi berkas bukan state_dict model")
    hasil = {}
    for nama, nilai in isi.items():
        for awalan in ("module.", "_orig_mod."):
            if nama.startswith(awalan):
                nama = nama[len(awalan):]
        hasil[nama] = nilai
    return hasil


def muat_model(path: Path) -> torch.nn.Module:
    """Membangun Swin-Tiny tanpa bobot pralatih, lalu memuat bobot hasil pelatihan."""
    model = timm.create_model(NAMA_ARSITEKTUR, pretrained=False, num_classes=len(KELAS),
                              drop_rate=0.3, drop_path_rate=0.1)
    try:
        isi = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoint buatan sendiri yang menyimpan objek selain tensor.
        isi = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(_ambil_state_dict(isi), strict=True)
    return model.eval()


def unduh_bobot_hf(repo_id: str, folder: Path = FOLDER_MODEL, token: str | None = None) -> None:
    """Mengunduh berkas bobot yang belum ada di folder model dari repository Hugging Face.

    Dipakai saat perangkat lunak berjalan di Streamlit Community Cloud, karena berkas bobot
    terlalu besar untuk disimpan di GitHub. Jika keempat berkas sudah ada, tidak ada yang diunduh.
    """
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    for _, _, berkas in DAFTAR_MODEL:
        if not (folder / berkas).is_file():
            hf_hub_download(repo_id=repo_id, filename=berkas, local_dir=folder, token=token)


def muat_semua_model(folder: Path = FOLDER_MODEL, repo_hf: str | None = None,
                     token: str | None = None) -> list[tuple[str, str, torch.nn.Module]]:
    if repo_hf and cek_berkas_bobot(folder):
        unduh_bobot_hf(repo_hf, folder, token)
    hilang = cek_berkas_bobot(folder)
    if hilang:
        raise BobotTidakDitemukan(hilang)
    return [(nama, loss, muat_model(folder / berkas)) for nama, loss, berkas in DAFTAR_MODEL]


@torch.inference_mode()
def prediksi(model: torch.nn.Module, tensor: torch.Tensor) -> np.ndarray:
    """Probabilitas tujuh kelas dari fungsi softmax."""
    return torch.softmax(model(tensor), dim=1)[0].numpy()
