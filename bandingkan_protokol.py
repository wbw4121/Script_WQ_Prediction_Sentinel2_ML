#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BANDINGKAN PROTOKOL ACAK vs GRUP (LOSO) + BIAS KONDISIONAL
==========================================================
Masukan: dua folder keluaran validasi_tiga_arah.py (--protokol acak dan --protokol grup).

1. perbandingan_protokol.csv : R2, RMSE, MAE, PBIAS, rasio median model vs ONLIMO; model vs lab (rasio, MAE).
2. bias_kondisional.csv       : bias rerata total vs bias per kuintil observasi (Q1 terendah – Q5 tertinggi),
                                kemiringan regresi prediksi~observasi, dan rasio simpangan baku prediksi/observasi.
   -> Menunjukkan mengapa bias rerata ~0 walau R2 rendah: model "menarik ke rerata"
      (nilai rendah diprediksi terlalu tinggi, nilai tinggi terlalu rendah, saling meniadakan).
3. kalibrasi_kuintil.png      : rerata prediksi vs rerata observasi per kuintil (garis 1:1 = sempurna).

Contoh:
  python bandingkan_protokol.py --acak hasil_validasi --grup hasil_validasi_grup --out hasil_banding_protokol
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False})
PARAM = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
WP = {"acak": "#0B4A9E", "grup": "#C2410C"}


def bias_kondisional(df, prot):
    rows, kal = [], []
    for t, x in df.groupby("target", sort=False):
        x = x.dropna(subset=["obs", "pred"])
        q = pd.qcut(x.obs.rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
        b = (x.pred - x.obs).groupby(q).mean()
        rel = ((x.pred - x.obs).groupby(q).mean() / x.obs.groupby(q).mean() * 100)
        slope = np.polyfit(x.obs, x.pred, 1)[0]
        rows.append({"param": t, "protokol": prot, "n": len(x), "R2": r2_score(x.obs, x.pred),
                     "bias_rerata": (x.pred - x.obs).mean(),
                     "PBIAS_%": 100 * (x.pred - x.obs).sum() / x.obs.sum(),
                     **{f"bias_{k}": v for k, v in b.items()},
                     "bias_relatif_Q1_%": rel.iloc[0], "bias_relatif_Q5_%": rel.iloc[-1],
                     "kemiringan_pred_obs": slope, "rasio_sd_pred_obs": x.pred.std() / x.obs.std(),
                     "MAE": (x.pred - x.obs).abs().mean(), "rerata_obs": x.obs.mean()})
        g = pd.DataFrame({"obs": x.obs.groupby(q).mean(), "pred": x.pred.groupby(q).mean()})
        kal.append(g.assign(param=t, protokol=prot).reset_index().rename(columns={"index": "kuintil"}))
    return pd.DataFrame(rows), pd.concat(kal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acak", required=True)
    ap.add_argument("--grup", required=True)
    ap.add_argument("--out", default="hasil_banding_protokol")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    R, BK, KAL = [], [], []
    for prot, folder in [("acak", a.acak), ("grup", a.grup)]:
        S = pd.read_csv(os.path.join(folder, "validasi_tiga_arah_ringkasan.csv"))
        mo = S[(S.perbandingan == "Model vs ONLIMO") & S.set.str.startswith("semua data latih")]
        ml = S[(S.perbandingan == "Model vs lab") & (S.set == "semua sampel lab dengan citra")]
        mt = S[(S.perbandingan == "Model vs lab") & (S.set == "subset tripel (ketiganya ada)")]
        for t in PARAM:
            r = {"param": t, "protokol": prot}
            for nm, D in [("onlimo", mo), ("lab", ml), ("lab_tripel", mt)]:
                x = D[D.param == t]
                if len(x):
                    x = x.iloc[0]
                    r.update({f"{nm}_n": x.n, f"{nm}_MAE": x.MAE, f"{nm}_PBIAS_%": x["PBIAS_%"],
                              f"{nm}_rasio_median": x["rasio_median_A/B"], f"{nm}_rho": x.rho_spearman})
                    if nm == "onlimo":
                        r.update({"onlimo_R2": x.R2, "onlimo_RMSE": x.RMSE})
            R.append(r)
        oof = pd.read_csv(os.path.join(folder, "prediksi_oof_model_vs_onlimo.csv"))
        b, k = bias_kondisional(oof, prot)
        BK.append(b); KAL.append(k)
    R, BK, KAL = pd.DataFrame(R), pd.concat(BK), pd.concat(KAL)
    R.round(3).to_csv(f"{a.out}/perbandingan_protokol.csv", index=False)
    BK.round(3).to_csv(f"{a.out}/bias_kondisional.csv", index=False)
    KAL.round(3).to_csv(f"{a.out}/kalibrasi_kuintil.csv", index=False)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, t in zip(axes.ravel(), PARAM):
        for prot in ["acak", "grup"]:
            k = KAL[(KAL.param == t) & (KAL.protokol == prot)]
            b = BK[(BK.param == t) & (BK.protokol == prot)].iloc[0]
            ax.plot(k.obs, k.pred, marker="o", ms=4, color=WP[prot],
                    label=f"{prot}: R² {b.R2:.2f}, PBIAS {b['PBIAS_%']:.0f}%".replace(".", ","))
        lo = min(KAL[KAL.param == t].obs.min(), KAL[KAL.param == t].pred.min())
        hi = max(KAL[KAL.param == t].obs.max(), KAL[KAL.param == t].pred.max())
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls="--")
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("Rerata observasi ONLIMO per kuintil", fontsize=7.5)
        ax.set_ylabel("Rerata prediksi", fontsize=7.5)
        ax.legend(fontsize=6.8, frameon=False, loc="upper left")
        ax.grid(color="0.93", lw=0.6)
    fig.suptitle("Kalibrasi per kuintil: titik di atas garis 1:1 = terlalu tinggi, di bawah = terlalu rendah", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{a.out}/kalibrasi_kuintil.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    with pd.option_context("display.width", 220):
        print(R[["param", "protokol", "onlimo_R2", "onlimo_MAE", "onlimo_PBIAS_%", "lab_rasio_median", "lab_MAE",
                 "lab_tripel_rasio_median"]].round(2).to_string(index=False))
        print()
        print(BK[["param", "protokol", "R2", "PBIAS_%", "bias_relatif_Q1_%", "bias_relatif_Q5_%",
                  "kemiringan_pred_obs", "rasio_sd_pred_obs"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
