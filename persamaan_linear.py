#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PERSAMAAN MODEL LINEAR (MLR, PLS, Elastic Net) DARI HASIL TAHAP 5
=================================================================
Membaca model final  <run>/model/model_<target>.joblib  dan, bila algoritmenya
linear (MLR, PLS, EN), menuliskan persamaannya dalam satuan asli fitur:

    y = b0 + b1*x1 + b2*x2 + ...

Pipeline tahap 5 = imputasi median -> seleksi Spearman -> StandardScaler -> model.
Karena seluruh langkah itu linear (untuk data tanpa nilai kosong), koefisien
dihitung langsung dari pipeline: b0 = f(0), bj = f(ej) - f(0). Cara ini tidak
bergantung pada versi scikit-learn.

Juga dilaporkan koefisien terstandar (beta = bj x simpangan baku fitur) untuk
membandingkan besar pengaruh antarfitur yang satuannya berbeda.

Catatan: bila tahap 5 memakai skala 'log', persamaan berlaku untuk ln(1 + y).

Pemakaian:
  python persamaan_linear.py --run hasil_tahap5grup_normal
  python persamaan_linear.py --run hasil_tahap5grup_normal --targets DO pH
Keluaran:
  <run>/persamaan_linear/koefisien_<target>.csv
  <run>/persamaan_linear/persamaan_linear.txt
"""
import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd

import tahap5_pemodelan as T5
import __main__  # model tahap 5 disimpan saat skrip dijalankan sebagai __main__
__main__.SpearmanSelector, __main__.ClipPLS = T5.SpearmanSelector, T5.ClipPLS

LINEAR = {"MLR", "PLS", "EN"}


def koefisien(pipe, fitur_masukan):
    """Koefisien setara dalam satuan asli fitur masukan (nol untuk fitur tak terpilih)."""
    n = len(fitur_masukan)
    X0 = pd.DataFrame(np.zeros((1, n)), columns=fitur_masukan)
    E = pd.DataFrame(np.eye(n), columns=fitur_masukan)
    f0 = float(np.ravel(pipe.predict(X0))[0])
    b = np.ravel(pipe.predict(E)) - f0
    s = pd.Series(b, index=fitur_masukan)
    return f0, s


def simpangan_baku(pipe, fitur_masukan):
    """Simpangan baku data latih tiap fitur terpilih (dari StandardScaler pipeline)."""
    sd = pd.Series(np.nan, index=fitur_masukan)
    if "sc" not in pipe.named_steps:
        return sd
    imp, sel, sc = pipe.named_steps["imp"], pipe.named_steps["sel"], pipe.named_steps["sc"]
    try:
        nama_imp = list(imp.get_feature_names_out(fitur_masukan))
    except Exception:
        nama_imp = list(fitur_masukan)
    terpilih = [nama_imp[i] for i in sel.keep_]
    sd.loc[terpilih] = sc.scale_
    return sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder hasil tahap 5 (berisi subfolder model/)")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--desimal", type=int, default=4)
    a = ap.parse_args()

    T5.set_skala(T5.baca_skala_run(a.run))
    files = sorted(glob.glob(os.path.join(a.run, "model", "model_*.joblib")))
    if not files:
        raise SystemExit(f"Tidak ada model di {os.path.abspath(os.path.join(a.run, 'model'))}")
    out = os.path.join(a.run, "persamaan_linear")
    os.makedirs(out, exist_ok=True)
    teks = []

    for f in files:
        t = os.path.basename(f)[len("model_"):-len(".joblib")]
        if a.targets and t not in a.targets:
            continue
        bnd = joblib.load(f)
        alg = bnd["algoritme"]
        judul = f"{t}: {alg} | {bnd['konfigurasi']} | {bnd['subset']}"
        if alg not in LINEAR:
            msg = f"{judul}\n  Bukan model linear -> tidak ada persamaan eksplisit " \
                  f"(lihat kontribusi_fitur.csv).\n"
            print(msg); teks.append(msg)
            continue

        fm = bnd["fitur_masukan"]
        b0, b = koefisien(bnd["pipeline"], fm)
        sd = simpangan_baku(bnd["pipeline"], fm)
        tab = pd.DataFrame({"fitur": fm, "koefisien": b.values, "simpangan_baku_fitur": sd.values})
        tab = tab[tab.koefisien.abs() > 1e-12].copy()
        tab["koefisien_terstandar"] = tab.koefisien * tab.simpangan_baku_fitur
        tab = tab.reindex(tab.koefisien_terstandar.abs().sort_values(ascending=False).index)
        baris0 = pd.DataFrame([{"fitur": "(intersep)", "koefisien": b0}])
        pd.concat([baris0, tab]).to_csv(os.path.join(out, f"koefisien_{t}.csv"), index=False)

        y = f"ln(1 + {t})" if bnd.get("log_target") else t
        d = a.desimal
        if tab.empty:
            pers = f"{y} = {b0:.{d}g}   (semua koefisien nol: model hanya memprediksi rata-rata)"
        else:
            suku = " ".join(f"{'+' if v >= 0 else '-'} {abs(v):.{d}g}·{n}"
                            for n, v in zip(tab.fitur, tab.koefisien))
            pers = f"{y} = {b0:.{d}g} {suku}"
        msg = (f"{judul}\n  {len(tab)} fitur dengan koefisien tidak nol "
               f"(dari {len(bnd['fitur_terpilih'])} fitur hasil seleksi Spearman)\n  {pers}\n")
        if not tab.empty:
            msg += "  5 koefisien terstandar terbesar (|beta|): " + ", ".join(
                f"{n} {v:+.3g}" for n, v in zip(tab.fitur[:5], tab.koefisien_terstandar[:5])) + "\n"
        print(msg); teks.append(msg)

    with open(os.path.join(out, "persamaan_linear.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(teks))
    print(f"Tersimpan di: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
