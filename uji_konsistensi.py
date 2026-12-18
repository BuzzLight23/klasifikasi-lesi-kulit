"""Pengujian konsistensi praproses (KN-01, skenario 12 Tabel IV-13).

Skrip ini menjalankan keempat model perangkat lunak pada citra data uji, lalu membandingkan
probabilitasnya dengan probabilitas yang disimpan notebook di test_preds.npz.
Pengujian dinyatakan sesuai apabila kelas prediksi sama dan selisih probabilitas paling besar
tidak melebihi toleransi (bawaan 0,02).

Contoh pemakaian:
  python uji_konsistensi.py --citra "D:/HAM10000" --hasil "D:/hasil_V2" --metadata "D:/HAM10000/HAM10000_metadata.csv"
  python uji_konsistensi.py --citra "D:/HAM10000" --hasil "D:/hasil_V2" --test-csv "D:/test.csv" --batas 100

--citra     folder yang berisi citra HAM10000 (subfolder ikut dicari)
--hasil     folder hasil_V2 dari notebook Skenario 2 (berisi ce_s42/test_preds.npz, dst.)
--test-csv  berkas test.csv dari notebook (folder _data). Jika tidak ada, gunakan --metadata
            dan pembagian data dibuat ulang dengan cara yang sama seperti notebook.
--batas     jumlah citra uji yang diperiksa (bawaan: semua citra uji)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import inti

SEED_MODEL = 42


def data_uji_dari_metadata(path_metadata: Path) -> pd.DataFrame:
    """Membuat ulang data uji persis seperti notebook: StratifiedGroupKFold 10 lipatan, seed 42, lipatan 0."""
    from sklearn.model_selection import StratifiedGroupKFold
    meta = pd.read_csv(path_metadata, sep=None, engine="python")
    meta["label"] = meta["dx"].map({k: i for i, k in enumerate(inti.KELAS)}).astype(int)
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    meta["fold"] = -1
    for f, (_, idx) in enumerate(sgkf.split(meta, meta["label"], groups=meta["lesion_id"])):
        meta.loc[meta.index[idx], "fold"] = f
    return meta[meta["fold"] == 0].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--citra", required=True, type=Path)
    ap.add_argument("--hasil", required=True, type=Path)
    ap.add_argument("--test-csv", type=Path)
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--model", type=Path, default=inti.FOLDER_MODEL)
    ap.add_argument("--batas", type=int, default=0)
    ap.add_argument("--toleransi", type=float, default=0.02)
    arg = ap.parse_args()

    if arg.test_csv:
        uji = pd.read_csv(arg.test_csv)
    elif arg.metadata:
        uji = data_uji_dari_metadata(arg.metadata)
    else:
        ap.error("isi --test-csv atau --metadata")
    uji["label"] = uji["dx"].map({k: i for i, k in enumerate(inti.KELAS)}).astype(int)

    lokasi = {p.stem: p for p in list(arg.citra.rglob("*.jpg")) + list(arg.citra.rglob("*.JPG"))}
    hilang = [i for i in uji["image_id"] if i not in lokasi]
    if hilang:
        raise SystemExit(f"{len(hilang)} citra uji tidak ditemukan di {arg.citra}, contoh: {hilang[:3]}")

    n = len(uji) if arg.batas <= 0 else min(arg.batas, len(uji))
    print(f"Citra uji: {len(uji)}, yang diperiksa: {n}")
    tensor = torch.cat([inti.praproses(Image.open(lokasi[i])) for i in uji["image_id"][:n]])

    semua_sesuai = True
    ringkasan = []
    for nama, loss, berkas in inti.DAFTAR_MODEL:
        kode = Path(berkas).stem
        npz = np.load(arg.hasil / f"{kode}_s{SEED_MODEL}" / "test_preds.npz")
        if len(npz["y_true"]) != len(uji) or not np.array_equal(npz["y_true"], uji["label"].to_numpy()):
            raise SystemExit(f"Urutan atau label data uji tidak cocok dengan {kode}_s{SEED_MODEL}/test_preds.npz. "
                             "Pastikan test.csv atau metadata berasal dari notebook yang sama.")
        model = inti.muat_model(arg.model / berkas)
        with torch.inference_mode():
            prob = torch.cat([torch.softmax(model(b), dim=1) for b in tensor.split(16)]).numpy()
        prob_nb = npz["probs"][:n].astype(np.float32)
        kelas_sama = (prob.argmax(1) == prob_nb.argmax(1)).mean()
        selisih = np.abs(prob - prob_nb).max()
        sesuai = kelas_sama == 1.0 and selisih <= arg.toleransi
        semua_sesuai &= sesuai
        ringkasan.append({"Model": nama, "Loss function": loss,
                          "Kelas prediksi sama (%)": round(100 * kelas_sama, 2),
                          "Selisih probabilitas terbesar": round(float(selisih), 5),
                          "Hasil": "Sesuai" if sesuai else "Tidak sesuai"})

    print(pd.DataFrame(ringkasan).to_string(index=False))
    print(f"\nKesimpulan: {'SESUAI' if semua_sesuai else 'TIDAK SESUAI'} (toleransi {arg.toleransi})")


if __name__ == "__main__":
    main()
