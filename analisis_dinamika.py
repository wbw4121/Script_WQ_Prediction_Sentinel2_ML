#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DINAMIKA LONGITUDINAL (HULU–HILIR) DAN MUSIMAN 8 PARAMETER ONLIMO
=================================================================
Longitudinal
  - Jarak sepanjang alur dari muara Kapuas Kecil (km) dihitung dari jaringan titik interpolasi 1 km.
  - Median & IQR per stasiun; Spearman median stasiun vs jarak dan vs lebar (stasiun Kapuas utama saja).
  - Median per zona: hilir/delta (< 60 km), tengah (60–445 km, sampai Sintang), hulu (> 445 km).
Musiman
  - Nilai relatif (nilai / median stasiun) per fase: awal hujan (Okt–Nov), puncak hujan (Des–Feb),
    akhir hujan (Mar), transisi (Apr–Mei), kemarau (Jun–Sep); per zona dan semua stasiun.
  - Uji tanda kemarau vs hujan antarstasiun (jumlah stasiun dengan median kemarau > hujan).
  - Spearman di dalam stasiun (peringkat per stasiun) terhadap hujan 30 hari dan limpasan 7 hari ERA5-Land.

Contoh:
  python analisis_dinamika.py --onlimo hasil_qc/onlimo_bersih.csv --data hasil_tahap3/dataset_latih_w1.csv \
     --points kapuas_points_gee.csv --out hasil_dinamika
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False})
PARAM = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
SAT = {"pH": "", **{p: "mg/L" for p in PARAM if p != "pH"}}
LOG = {"TSS", "COD", "BOD", "TDS", "Nitrat", "Amonia"}
FASE = {10: "awal hujan\n(Okt–Nov)", 11: "awal hujan\n(Okt–Nov)", 12: "puncak hujan\n(Des–Feb)", 1: "puncak hujan\n(Des–Feb)",
        2: "puncak hujan\n(Des–Feb)", 3: "akhir hujan\n(Mar)", 4: "transisi\n(Apr–Mei)", 5: "transisi\n(Apr–Mei)",
        6: "kemarau\n(Jun–Sep)", 7: "kemarau\n(Jun–Sep)", 8: "kemarau\n(Jun–Sep)", 9: "kemarau\n(Jun–Sep)"}
URUT_FASE = ["awal hujan\n(Okt–Nov)", "puncak hujan\n(Des–Feb)", "akhir hujan\n(Mar)", "transisi\n(Apr–Mei)",
             "kemarau\n(Jun–Sep)"]
ZONA = ["hilir/delta (<60 km)", "tengah (60–445 km)", "hulu (>445 km)"]
WZ = dict(zip(ZONA, ["#0B4A9E", "#C2410C", "#15803D"]))


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


def jarak_muara(seg, chain, g):
    """Jarak sepanjang alur dari muara Kapuas Kecil (km). Sambungan antarsegmen dihitung dari geometri titik."""
    c1_end = g[g.segment == 1].chain_km.max()
    def near_chain(seg_target, seg_from):
        s = g[g.segment == seg_from].iloc[0]
        x = g[g.segment == seg_target]
        return x.chain_km.values[np.argmin(np.hypot(x.longitude - s.longitude, x.latitude - s.latitude))]
    j3 = c1_end - near_chain(1, 3)                  # muara -> pangkal segmen 3 (percabangan delta)
    j2 = c1_end - near_chain(1, 2)                  # muara -> pangkal Landak (Pontianak)
    s5 = g[g.segment == 5]
    x3 = g[g.segment == 3]
    e5 = s5.iloc[-1]
    c3_sek = x3.chain_km.values[np.argmin(np.hypot(x3.longitude - e5.longitude, x3.latitude - e5.latitude))]
    c3_sintang = x3.chain_km.values[np.argmin(np.hypot(x3.longitude - g[g.segment == 7].iloc[0].longitude,
                                                       x3.latitude - g[g.segment == 7].iloc[0].latitude))]
    L5 = s5.chain_km.max()
    out = []
    for s, c in zip(seg, chain):
        if s == 1: out.append(c1_end - c)
        elif s == 2: out.append(j2 + c)
        elif s == 3: out.append(j3 + c)
        elif s == 7: out.append(j3 + c3_sintang + c)
        elif s == 5: out.append(j3 + c3_sek + (L5 - c))
        elif s in (4, 6): out.append(j3 + c3_sek + L5 + c + 1)
        elif s == 8: out.append(np.nan)
        else: out.append(np.nan)
    return np.array(out), j3 + c3_sintang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onlimo", required=True)
    ap.add_argument("--data", required=True, help="dataset_latih_w1.csv (hujan ERA5 per stasiun–tanggal)")
    ap.add_argument("--points", required=True, help="kapuas_points_gee.csv")
    ap.add_argument("--params", nargs="*", default=PARAM)
    ap.add_argument("--out", default="hasil_dinamika")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = pd.read_csv(a.points, sep=None, engine="python")
    o = pd.read_csv(a.onlimo, parse_dates=["date"])

    # ---- metadata stasiun ----
    st = o.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), lebar_m=("width_m", "first"))
    D = hav(st.lat.values[:, None], st.lon.values[:, None], g.latitude.values[None], g.longitude.values[None])
    i = D.argmin(1)
    st["segment"], st["chain_km"] = g.segment.values[i], g.chain_km.values[i]
    st["jarak_muara_km"], km_sintang = jarak_muara(st.segment, st.chain_km, g)
    nama = {1: "Kapuas (delta)", 2: "Landak", 3: "Kapuas", 4: "Sekadau", 5: "Sekadau", 6: "Sekadau", 7: "Kapuas (hulu)", 8: "Melawi"}
    st["sungai"] = [("Melawi" if (s == 3 and c > 391) else nama.get(s, "?")) for s, c in zip(st.segment, st.chain_km)]
    st["kelompok"] = np.where(st.sungai.str.startswith("Kapuas"), "Kapuas utama", "anak sungai")
    st["zona"] = np.where(st.jarak_muara_km < 60, ZONA[0], np.where(st.jarak_muara_km <= km_sintang, ZONA[1], ZONA[2]))
    o = o.merge(st[["zona", "kelompok", "jarak_muara_km", "sungai"]], left_on="station", right_index=True)
    o["fase"] = o.date.dt.month.map(FASE)
    o["musim3"] = np.where(o.date.dt.month.isin([6, 7, 8, 9]), "kemarau",
                           np.where(o.date.dt.month.isin([4, 5]), "transisi", "hujan"))

    d = pd.read_csv(a.data, parse_dates=["date"])
    lon_rows, mus_rows, fase_rows, stat_rows = [], [], [], []
    for p in a.params:
        x = o[o[p].notna()]
        med = x.groupby("station")[p].agg(median="median", q25=lambda v: v.quantile(.25), q75=lambda v: v.quantile(.75), n="size")
        S = st.join(med, how="inner")
        for _, r in S.reset_index().iterrows():
            stat_rows.append({"param": p, **r.to_dict()})
        U = S[S.kelompok == "Kapuas utama"]
        rj = stats.spearmanr(U.jarak_muara_km, U["median"]) if len(U) >= 5 else (np.nan, np.nan)
        rw = stats.spearmanr(U.lebar_m, U["median"]) if len(U) >= 5 else (np.nan, np.nan)
        rw_all = stats.spearmanr(S.lebar_m, S["median"])
        zm = U.groupby("zona")["median"].median()
        lon_rows.append({"param": p, "n_stasiun_utama": len(U), "rho_jarak_muara": rj[0], "p_jarak": rj[1],
                         "rho_lebar_utama": rw[0], "p_lebar_utama": rw[1], "rho_lebar_semua": rw_all[0], "p_lebar_semua": rw_all[1],
                         **{f"median_{z.split(' ')[0]}": zm.get(z, np.nan) for z in ZONA},
                         "median_anak_sungai": S[S.kelompok == "anak sungai"]["median"].median()})
        # musiman
        x = x.copy()
        x["rel"] = x[p] / x.groupby("station")[p].transform("median")
        for zn, y in [("semua stasiun", x)] + [(z, x[x.zona == z]) for z in ZONA]:
            f = y.groupby("fase").rel.median()
            for fz in URUT_FASE:
                fase_rows.append({"param": p, "zona": zn, "fase": fz.replace("\n", " "), "rel_median": f.get(fz, np.nan)})
        M = x.groupby(["station", "musim3"])[p].median().unstack()
        M = M.dropna(subset=["kemarau", "hujan"])
        k = int((M.kemarau > M.hujan).sum()); n = len(M)
        bt = stats.binomtest(k, n, 0.5) if n else None
        dd = d[d[p].notna()]
        r30 = stats.spearmanr(dd.groupby("station").P_acc30.rank(pct=True), dd.groupby("station")[p].rank(pct=True), nan_policy="omit")
        rro = stats.spearmanr(dd.groupby("station").RO_acc7.rank(pct=True), dd.groupby("station")[p].rank(pct=True), nan_policy="omit")
        zr = (M.kemarau / M.hujan).groupby(st.zona).median()
        mus_rows.append({"param": p, "stasiun_kemarau_gt_hujan": f"{k}/{n}", "p_uji_tanda": bt.pvalue if bt else np.nan,
                         "rasio_median_kemarau_hujan": (M.kemarau / M.hujan).median(),
                         **{f"rasio_{z.split(' ')[0]}": zr.get(z, np.nan) for z in ZONA},
                         "rho_dalam_stasiun_hujan30": r30[0], "p_hujan30": r30[1],
                         "rho_dalam_stasiun_limpasan7": rro[0], "p_limpasan7": rro[1]})

    L, MU, F = pd.DataFrame(lon_rows), pd.DataFrame(mus_rows), pd.DataFrame(fase_rows)
    st.round(3).to_csv(f"{a.out}/stasiun_jarak_muara.csv")
    pd.DataFrame(stat_rows).round(3).to_csv(f"{a.out}/median_per_stasiun.csv", index=False)
    L.round(3).to_csv(f"{a.out}/longitudinal_ringkasan.csv", index=False)
    MU.round(3).to_csv(f"{a.out}/musiman_ringkasan.csv", index=False)
    F.round(3).to_csv(f"{a.out}/musiman_per_fase_zona.csv", index=False)

    # ---- gambar 1: profil longitudinal ----
    n = len(a.params)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(13, 6.2), squeeze=False)
    SR = pd.DataFrame(stat_rows)
    for ax, p in zip(axes.ravel(), a.params):
        S = SR[SR.param == p]
        for kel, mk in [("Kapuas utama", "o"), ("anak sungai", "^")]:
            s = S[S.kelompok == kel]
            for z in ZONA:
                q = s[s.zona == z]
                if len(q):
                    ax.errorbar(q.jarak_muara_km, q["median"], yerr=[q["median"] - q.q25, q.q75 - q["median"]],
                                fmt=mk, ms=5, color=WZ[z], mfc=WZ[z] if kel == "Kapuas utama" else "white",
                                ecolor=WZ[z], elinewidth=0.7, capsize=1.5, lw=0)
        U = S[S.kelompok == "Kapuas utama"].sort_values("jarak_muara_km")
        ax.plot(U.jarak_muara_km, U["median"], color="0.6", lw=0.8, zorder=0)
        r = L.set_index("param").loc[p]
        ax.set_title(f"{p}  (ρ jarak = {r.rho_jarak_muara:+.2f}, p = {r.p_jarak:.2f})".replace(".", ","), fontsize=9)
        if p in LOG:
            ax.set_yscale("log")
        ax.axvline(km_sintang, color="0.75", lw=0.6, ls=":")
        ax.set_xlabel("Jarak dari muara (km)", fontsize=8)
        ax.set_ylabel(f"{p} {SAT[p]}".strip(), fontsize=8)
        ax.grid(color="0.93", lw=0.6)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    h = [plt.Line2D([], [], marker="o", ls="", color=WZ[z], label=z) for z in ZONA] + \
        [plt.Line2D([], [], marker="o", ls="", color="0.3", label="Kapuas utama"),
         plt.Line2D([], [], marker="^", ls="", color="0.3", mfc="white", label="anak sungai")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f"{a.out}/profil_longitudinal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- gambar 2: peta panas musiman per zona ----
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9), sharey=True)
    norm = TwoSlopeNorm(vmin=0.6, vcenter=1.0, vmax=1.5)
    for ax, zn in zip(axes, ["semua stasiun"] + ZONA):
        P = F[F.zona == zn].pivot(index="param", columns="fase", values="rel_median")
        P = P.reindex(index=a.params, columns=[f.replace("\n", " ") for f in URUT_FASE])
        im = ax.imshow(P.values, cmap="RdBu_r", norm=norm, aspect="auto")
        for (ii, jj), v in np.ndenumerate(P.values):
            if np.isfinite(v):
                ax.text(jj, ii, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=7,
                        color="white" if abs(v - 1) > 0.3 else "black")
        ax.set_xticks(range(len(URUT_FASE)))
        ax.set_xticklabels(URUT_FASE, fontsize=6.8)
        ax.set_yticks(range(len(a.params)))
        ax.set_yticklabels(a.params)
        ax.set_title(zn, fontsize=9)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("Nilai relatif (÷ median stasiun)", fontsize=8)
    fig.savefig(f"{a.out}/pola_musiman_per_zona.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with pd.option_context("display.width", 200):
        print("LONGITUDINAL (stasiun Kapuas utama):\n", L.round(2).to_string(index=False))
        print("\nMUSIMAN:\n", MU.round(2).to_string(index=False))
        print("\nRELATIF PER FASE (semua stasiun):\n",
              F[F.zona == "semua stasiun"].pivot(index="param", columns="fase", values="rel_median").reindex(a.params).round(2).to_string())


if __name__ == "__main__":
    main()
