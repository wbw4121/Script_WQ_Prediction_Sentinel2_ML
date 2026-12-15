#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ANALISIS POLA MUSIMAN TSS (ONLIMO) TERHADAP CURAH HUJAN (ERA5-Land) DAN DATA LAB
================================================================================
1. TSS relatif (TSS / median stasiun) per bulan dan per zona sungai (hilir-pasut, tengah, hulu).
2. Fase musim: awal hujan (Okt–Nov), puncak hujan (Des–Feb), akhir hujan (Mar),
   transisi (Apr–Mei), kemarau (Jun–Sep).
3. Korelasi Spearman TSS–hujan (gabungan dan di dalam stasiun, peringkat per stasiun).
4. Rasio median TSS kemarau/hujan per stasiun.
5. Pembanding data lab: situs yang diukur di musim hujan dan kemarau.

Contoh:
  python analisis_tss_musim.py --onlimo hasil_qc/onlimo_bersih.csv --data hasil_tahap3/dataset_latih_w1.csv \
     --lab manual_kapuas_terpilih.csv --out hasil_tss_musim
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False})
FASE = {10: "1 awal hujan (Okt–Nov)", 11: "1 awal hujan (Okt–Nov)", 12: "2 puncak hujan (Des–Feb)",
        1: "2 puncak hujan (Des–Feb)", 2: "2 puncak hujan (Des–Feb)", 3: "3 akhir hujan (Mar)",
        4: "4 transisi (Apr–Mei)", 5: "4 transisi (Apr–Mei)", 6: "5 kemarau (Jun–Sep)", 7: "5 kemarau (Jun–Sep)",
        8: "5 kemarau (Jun–Sep)", 9: "5 kemarau (Jun–Sep)"}
WZ = {"hilir (pasut, Pontianak)": "#0B4A9E", "tengah (Sanggau–Sekadau–Landak)": "#C2410C", "hulu (Sintang–Kapuas Hulu)": "#15803D"}


def zona(lon, b1=109.5, b2=111.0):
    return np.where(lon < b1, "hilir (pasut, Pontianak)", np.where(lon < b2, "tengah (Sanggau–Sekadau–Landak)",
                                                                  "hulu (Sintang–Kapuas Hulu)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onlimo", required=True)
    ap.add_argument("--data", required=True, help="dataset_latih_w1.csv (berisi hujan ERA5 per stasiun–tanggal)")
    ap.add_argument("--lab", default=None)
    ap.add_argument("--param", default="TSS")
    ap.add_argument("--out", default="hasil_tss_musim")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = a.param
    lap = []

    o = pd.read_csv(a.onlimo, parse_dates=["date"])
    o = o[o[P].notna()].copy()
    o["bulan"], o["zona"] = o.date.dt.month, zona(o.lon)
    o["rel"] = o[P] / o.groupby("station")[P].transform("median")
    o["fase"] = o.bulan.map(FASE)

    # 1–2. pola bulanan dan fase
    B = o.groupby(["zona", "bulan"]).agg(rel_median=("rel", "median"), n=("rel", "size")).reset_index()
    B.to_csv(f"{a.out}/{P}_relatif_per_bulan_zona.csv", index=False)
    F = o.groupby(["zona", "fase"]).rel.median().unstack()
    F.loc["semua stasiun"] = o.groupby("fase").rel.median()
    F.round(2).to_csv(f"{a.out}/{P}_relatif_per_fase.csv")
    lap.append(f"{P} relatif (TSS/median stasiun) per fase musim:\n" + F.round(2).to_string())

    # 3. korelasi dengan hujan ERA5
    d = pd.read_csv(a.data, parse_dates=["date"])
    d = d[d[P].notna()].copy()
    d["zona"] = zona(d.lon)
    kor = []
    for c in ["P_lag0", "P_acc3", "P_acc7", "P_acc14", "P_acc30", "RO_acc7", "SM1"]:
        if c not in d:
            continue
        for zn, x in [("semua", d)] + list(d.groupby("zona")):
            r_g = stats.spearmanr(x[c], x[P], nan_policy="omit")
            ra = x.groupby("station")[c].rank(pct=True)
            rb = x.groupby("station")[P].rank(pct=True)
            r_w = stats.spearmanr(ra, rb, nan_policy="omit")
            kor.append({"fitur": c, "zona": zn, "n": len(x), "rho_gabungan": r_g[0], "p_gabungan": r_g[1],
                        "rho_dalam_stasiun": r_w[0], "p_dalam_stasiun": r_w[1]})
    K = pd.DataFrame(kor)
    K.to_csv(f"{a.out}/korelasi_{P}_hujan.csv", index=False)
    lap.append("\nSpearman TSS–hujan/limpasan (dalam stasiun):\n" +
               K.pivot(index="fitur", columns="zona", values="rho_dalam_stasiun").round(2).to_string())

    # 4. rasio kemarau/hujan per stasiun
    o["musim3"] = np.where(o.bulan.isin([6, 7, 8, 9]), "kemarau", np.where(o.bulan.isin([4, 5]), "transisi", "hujan"))
    S = o.groupby(["station", "musim3"])[P].median().unstack()
    S["rasio_kemarau_hujan"] = S.kemarau / S.hujan
    meta = o.groupby("station").agg(zona=("zona", "first"), lon=("lon", "first"), lebar_m=("width_m", "first"))
    S = meta.join(S).sort_values("lon")
    S.round(2).to_csv(f"{a.out}/{P}_rasio_kemarau_hujan_per_stasiun.csv")
    lap.append("\nRasio median kemarau/hujan per zona (median antarstasiun):\n" +
               S.groupby("zona").rasio_kemarau_hujan.median().round(2).to_string())
    lap.append(f"Stasiun dengan rasio > 1: {(S.rasio_kemarau_hujan > 1).sum()} dari {S.rasio_kemarau_hujan.notna().sum()}")

    # 5. data lab
    if a.lab and os.path.exists(a.lab):
        L = pd.read_csv(a.lab, parse_dates=["date"])
        L["musim3"] = np.where(L.date.dt.month.isin([6, 7, 8, 9]), "kemarau",
                               np.where(L.date.dt.month.isin([4, 5]), "transisi", "hujan"))
        W = L.groupby(["site_id", "musim3"])[P].median().unstack()
        if {"kemarau", "hujan"} <= set(W.columns):
            W = W.dropna(subset=["kemarau", "hujan"])
            W["rasio"] = W.kemarau / W.hujan
            W = W.join(L.groupby("site_id").agg(nama=("nama", "first"), lon=("lon", "first")))
            W["zona"] = zona(W.lon)
            W.round(2).to_csv(f"{a.out}/lab_{P}_kemarau_vs_hujan.csv")
            lap.append(f"\nData lab: situs diukur di hujan & kemarau = {len(W)}; rasio median kemarau/hujan = "
                       f"{W.rasio.median():.2f}; situs dengan rasio > 1 = {(W.rasio > 1).sum()}")
            lap.append(W.groupby("zona").rasio.agg(["median", "size"]).round(2).to_string())

    # gambar
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    pm = d.groupby(d.date.dt.month).P_acc30.median() if "P_acc30" in d else None
    if pm is not None:
        ax2 = ax.twinx()
        ax2.bar(pm.index, pm.values, color="0.88", width=0.7, zorder=0)
        ax2.set_ylabel("Hujan 30 hari ERA5-Land, median (mm)", color="0.45")
        ax2.tick_params(axis="y", colors="0.45")
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for zn, x in B.groupby("zona"):
        ax.plot(x.bulan, x.rel_median, marker="o", ms=3.5, lw=1.6, color=WZ.get(zn), label=zn)
    ax.axhline(1, color="0.5", lw=0.7, ls="--")
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_ylabel(f"{P} relatif (÷ median stasiun)")
    ax.set_xlabel("Bulan")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title(f"(a) Pola bulanan {P} ONLIMO dan curah hujan", fontsize=9.5)
    ax = axes[1]
    s = S.dropna(subset=["rasio_kemarau_hujan"])
    ax.scatter(s.lon, s.rasio_kemarau_hujan, c=[WZ.get(z) for z in s.zona], s=30, zorder=3)
    ax.axhline(1, color="0.5", lw=0.7, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("Bujur (°BT) – hilir ← → hulu")
    ax.set_ylabel(f"Rasio median {P} kemarau / hujan")
    ax.set_title("(b) Rasio kemarau/hujan per stasiun", fontsize=9.5)
    for ax_ in axes:
        ax_.grid(color="0.93", lw=0.6)
    fig.tight_layout()
    fig.savefig(f"{a.out}/{P}_pola_musiman.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    open(f"{a.out}/ringkasan_{P}_musim.txt", "w").write("\n".join(lap))
    print("\n".join(lap))


if __name__ == "__main__":
    main()
