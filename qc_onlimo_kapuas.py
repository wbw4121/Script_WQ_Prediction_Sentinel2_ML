#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KONTROL KUALITAS (QC) + EDA DATA ONLIMO SUNGAI KAPUAS
=====================================================
Alur:
  1. Baca & parse data mentah ('-' -> NaN, teks -> angka)
  2. EDA SEBELUM QC  (statistik, ketersediaan data, distribusi, korelasi, musiman)
  3. QC berlapis (setiap aturan menghasilkan FLAG, bukan langsung dihapus)
       Q1  Rentang fisik
       Q2  Nilai mentok batas atas sensor (saturasi)
       Q3  Nilai nol / di bawah batas deteksi (DL)
       Q4  Harmonisasi satuan TDS antar-generasi stasiun
       Q5  Sensor macet (flatline: nilai identik berturut-turut)
       Q6  Anomali serentak lintas stasiun (common-mode)
       Q7  Periode drift/tak realistis (median bergulir di atas ambang)
       Q8  Konsistensi kimia (BOD <= COD; DO <= 150 % saturasi)
       Q9  Outlier temporal per stasiun (filter Hampel pada log; MAD, bukan 3-sigma)
       Q10 Eksklusi manual hasil inspeksi visual (drift landai/biofouling)
  4. EDA SESUDAH QC + perbandingan sebelum/sesudah
  5. Keluaran: data bersih, tabel flag, ringkasan QC, laporan HTML

Penggunaan:
  python qc_onlimo_kapuas.py --input Datasetraw_ONLIMOkapuas.xlsx --out hasil_qc

Semua ambang ada di blok KONFIGURASI dan perlu dicek ulang dengan informasi
sensor/satuan dari KLHK.
"""
import argparse
import base64
import io
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")

# ============================== KONFIGURASI =================================
PARAMS = {  # kolom mentah -> nama pendek, satuan
    "PH_avg_vld": ("pH", "-"),
    "DO_avg_vld": ("DO", "mg/L"),
    "TDS_avg_vld": ("TDS", "mg/L"),
    "COD_avg_vld": ("COD", "mg/L"),
    "BOD_avg_vld": ("BOD", "mg/L"),
    "TSS_avg_vld": ("TSS", "mg/L"),
    "NITRAT_avg_vld": ("Nitrat", "mg/L"),
    "AMONIA_avg_vld": ("Amonia", "mg/L"),
    "Suhu_avg": ("Suhu", "°C"),
}
TARGETS = ["TDS", "TSS", "DO", "Nitrat", "COD", "pH", "BOD", "Amonia"]

# Q1 rentang fisik yang masuk akal untuk sungai (gambut tropis)
RANGE = {
    "pH": (3.0, 10.0), "DO": (0.0, 15.0), "TDS": (0.0, 2000.0), "COD": (0.0, 1500.0),
    "BOD": (0.0, 500.0), "TSS": (0.0, 5000.0), "Nitrat": (0.0, 200.0),
    "Amonia": (0.0, 200.0), "Suhu": (18.0, 38.0),
}
# Q2 batas atas sensor (nilai >= ini dianggap saturasi)
SENSOR_CAP = {"Nitrat": 199.9, "Amonia": 199.0, "TDS": 29000.0, "TSS": 4950.0}
# Q3 nilai nol: 'invalid' (dibuang) atau 'censored' (di bawah DL, diganti DL/2)
ZERO_RULE = {"TDS": "invalid", "TSS": "invalid", "COD": "invalid", "BOD": "invalid",
             "DO": "invalid", "pH": "invalid", "Suhu": "invalid",
             "Amonia": "censored", "Nitrat": "censored"}
# Q4 TDS: stasiun dengan median < ambang dianggap melapor dalam g/L (×1000).
#     ASUMSI – wajib dikonfirmasi ke KLHK.
TDS_UNIT_FIX = True
TDS_GL_MEDIAN_THRESHOLD = 1.0
# Q3b DL = nilai positif terkecil yang muncul >= DL_MIN_FREQ kali (resolusi pelaporan)
DL_MIN_FREQ = 10
# Q5 flatline: panjang run minimum nilai identik (di atas DL). Deret beresolusi
#     kasar (resolusi/median > FLATLINE_MAX_RES) dilewati: nilai berulang di sana
#     akibat pembulatan, bukan sensor macet.
FLATLINE_MIN_RUN = 5
FLATLINE_MAX_RES = 0.05
# Q6 anomali serentak: rasio thd median stasiun & proporsi stasiun aktif
COMMON_MODE = {"TDS": 10.0, "TSS": 5.0, "COD": 5.0, "BOD": 5.0,
               "Nitrat": 10.0, "Amonia": 50.0}
COMMON_MODE_FRAC = 0.5
COMMON_MODE_MIN_ST = 3
# Q7 drift: median bergulir 7 hari di atas ambang -> periode sensor dicurigai
DRIFT = {"Amonia": 10.0, "Nitrat": 50.0, "TDS": 500.0}
DRIFT_WINDOW = 7
# Q10 eksklusi manual hasil inspeksi visual: (stasiun, parameter, mulai, selesai)
#   contoh: ("KLHK155", "Nitrat", "2025-06-01", "2026-01-31")
MANUAL_EXCLUDE = []
# Q8 konsistensi kimia
DO_SAT_MAX = 1.5            # DO > 150 % saturasi -> flag
DEFAULT_TEMP = 28.0         # bila suhu in situ kosong
# Q9 Hampel (pada log1p)
HAMPEL_WINDOW = 15          # hari (terpusat)
HAMPEL_K = 3.5              # ambang modified z (Iglewicz & Hoaglin 1993)
# deviasi minimum agar dianggap outlier (hindari flag perubahan sangat kecil
# pada deret yang sangat stabil): absolut untuk pH/Suhu, relatif untuk lainnya
HAMPEL_MIN_ABS = {"pH": 0.5, "Suhu": 1.5}
HAMPEL_MIN_REL = 0.30

GEN1 = {"KLHK40", "KLHK149", "KLHK150", "KLHK151", "KLHK152", "KLHK153", "KLHK154", "KLHK155"}

# ============================== UTILITAS ====================================
FIGS = {}  # nama -> PNG base64 (untuk laporan HTML)


def savefig(fig, outdir, name):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name + ".png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    FIGS[os.path.basename(outdir) + "/" + name] = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)


def load(path):
    if path.lower().endswith((".xlsx", ".xls")):
        d = pd.read_excel(path)
    else:
        d = pd.read_csv(path, sep=None, engine="python")
    d = d.rename(columns={"Tanggal": "date", "STASIUN": "station", "Lat": "lat",
                          "Long": "lon", "Lebar Sungai": "width_m"})
    d["date"] = pd.to_datetime(d["date"])
    for raw, (short, _) in PARAMS.items():
        d[short] = pd.to_numeric(d[raw].replace("-", np.nan), errors="coerce")
    d["gen"] = np.where(d["station"].isin(GEN1), "gen1", "gen2")
    keep = ["date", "station", "lat", "lon", "width_m", "gen"] + [p[0] for p in PARAMS.values()]
    return d[keep].sort_values(["station", "date"]).reset_index(drop=True)


def station_order(d):
    return d.groupby("station")["lon"].first().sort_values().index.tolist()


def season(m):
    return np.where(np.isin(m, [6, 7, 8, 9]), "Kemarau (JJAS)",
                    np.where(np.isin(m, [4, 5]), "Transisi (AM)", "Hujan (ONDJFM)"))

# ================================= EDA ======================================


def eda(d, outdir, label):
    cols = [p[0] for p in PARAMS.values()]
    order = station_order(d)
    res = {}
    os.makedirs(outdir, exist_ok=True)

    # 1. Statistik deskriptif
    desc = d[cols].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).T
    desc["missing_%"] = 100 * d[cols].isna().mean()
    desc["zero_%"] = 100 * (d[cols] == 0).sum() / d[cols].notna().sum()
    desc["skew"] = d[cols].skew()
    desc.round(3).to_csv(os.path.join(outdir, "statistik_deskriptif.csv"))
    res["desc"] = desc

    # 2. Ketersediaan data per stasiun x parameter
    avail = d.groupby("station")[cols].count().loc[order]
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(avail.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(order)), order)
    for i in range(avail.shape[0]):
        for j in range(avail.shape[1]):
            ax.text(j, i, avail.values[i, j], ha="center", va="center", fontsize=7,
                    color="w" if avail.values[i, j] < avail.values.max() * .6 else "k")
    fig.colorbar(im, label="jumlah hari valid")
    ax.set_title(f"Ketersediaan data (hari) – {label}  [stasiun urut barat→timur]")
    savefig(fig, outdir, "01_ketersediaan")

    # 3. Cakupan temporal (timeline) untuk parameter target
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(12, 1.3 * len(TARGETS)), sharex=True)
    for ax, p in zip(axes, TARGETS):
        for k, s in enumerate(order):
            t = d.loc[(d.station == s) & d[p].notna(), "date"]
            ax.plot(t, np.full(len(t), k), "|", ms=3, color="tab:blue")
        ax.set_yticks([]); ax.set_ylabel(p, rotation=0, ha="right", va="center")
    axes[0].set_title(f"Cakupan temporal per stasiun – {label}")
    savefig(fig, outdir, "02_cakupan_temporal")

    # 4. Distribusi (histogram log10)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, p in zip(axes.ravel(), cols):
        v = d[p].dropna()
        v = v[v > 0]
        if len(v):
            ax.hist(np.log10(v), bins=50, color="tab:blue", alpha=.8)
        ax.set_title(f"log10 {p} (n={len(v)})", fontsize=9)
    fig.suptitle(f"Distribusi – {label}")
    savefig(fig, outdir, "03_histogram")

    # 5. Boxplot per stasiun
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, p in zip(axes.ravel(), cols):
        data = [d.loc[d.station == s, p].dropna().values for s in order]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(order) + 1), [s.replace("KLHK", "") for s in order],
                      rotation=90, fontsize=7)
        if p not in ("pH", "Suhu", "DO"):
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(p, fontsize=9)
    fig.suptitle(f"Sebaran per stasiun (tanpa pencilan) – {label}")
    savefig(fig, outdir, "04_boxplot_stasiun")

    # 6. Pola musiman (median bulanan lintas stasiun)
    d2 = d.assign(month=d.date.dt.month)
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for ax, p in zip(axes.ravel(), cols):
        g = d2.groupby("month")[p]
        med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
        ax.fill_between(med.index, q1, q3, alpha=.3)
        ax.plot(med.index, med, "o-")
        ax.set_xticks(range(1, 13)); ax.set_title(p, fontsize=9)
    fig.suptitle(f"Pola bulanan (median & IQR) – {label}")
    savefig(fig, outdir, "05_musiman_bulanan")

    # 7. Korelasi Spearman
    corr = d[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title(f"Korelasi Spearman – {label}")
    savefig(fig, outdir, "06_korelasi")
    corr.round(3).to_csv(os.path.join(outdir, "korelasi_spearman.csv"))

    # 8. Partisi varians: antar-stasiun vs dalam-stasiun, & efek generasi sensor
    rows = []
    for p in cols:
        s = d[[p, "station", "gen"]].dropna()
        if len(s) < 10:
            continue
        tot = s[p].var()
        between = s.groupby("station")[p].transform("mean").var()
        g1, g2 = s.loc[s.gen == "gen1", p], s.loc[s.gen == "gen2", p]
        mw = stats.mannwhitneyu(g1, g2) if len(g1) > 5 and len(g2) > 5 else None
        ss = season(d.loc[s.index, "date"].dt.month.values)
        grp = [s.loc[ss == k, p] for k in ["Hujan (ONDJFM)", "Transisi (AM)", "Kemarau (JJAS)"]]
        grp = [x for x in grp if len(x) > 5]
        kw = stats.kruskal(*grp) if len(grp) >= 2 else None
        rows.append({"param": p, "n": len(s), "between_station_var_share": between / tot,
                     "median_gen1": g1.median(), "median_gen2": g2.median(),
                     "MannWhitney_p_gen": mw.pvalue if mw else np.nan,
                     "KruskalWallis_p_musim": kw.pvalue if kw else np.nan})
    vp = pd.DataFrame(rows)
    vp.round(4).to_csv(os.path.join(outdir, "partisi_varians_generasi_musim.csv"), index=False)
    res["vp"] = vp

    # 9. Contoh deret waktu per parameter (semua stasiun)
    fig, axes = plt.subplots(len(TARGETS), 1, figsize=(13, 2 * len(TARGETS)), sharex=True)
    for ax, p in zip(axes, TARGETS):
        for s in order:
            t = d[d.station == s]
            ax.plot(t.date, t[p], lw=.5)
        if p not in ("pH", "DO"):
            ax.set_yscale("symlog", linthresh=0.1)
        ax.set_ylabel(p)
    axes[0].set_title(f"Deret waktu semua stasiun – {label}")
    savefig(fig, outdir, "07_deret_waktu")
    return res

# ================================== QC ======================================


def flag(F, mask, p, code):
    """Tambahkan kode flag ke kolom flag parameter p."""
    mask = mask.fillna(False)
    F.loc[mask, p] = F.loc[mask, p].where(F.loc[mask, p] == "", F.loc[mask, p] + ";") + code
    return int(mask.sum())


def do_saturation(T):
    """DO jenuh air tawar (mg/L), APHA/Benson-Krause, tekanan 1 atm."""
    Tk = T + 273.15
    ln = (-139.34411 + 1.575701e5 / Tk - 6.642308e7 / Tk ** 2
          + 1.243800e10 / Tk ** 3 - 8.621949e11 / Tk ** 4)
    return np.exp(ln)


def qc(d):
    cols = [p[0] for p in PARAMS.values()]
    v = d.copy()                                    # nilai setelah koreksi
    F = pd.DataFrame("", index=d.index, columns=cols)  # flag
    log = []

    def L(step, p, n, note=""):
        log.append({"langkah": step, "param": p, "n_flag": n, "keterangan": note})

    # Q1 rentang fisik
    for p, (lo, hi) in RANGE.items():
        n = flag(F, (v[p] < lo) | (v[p] > hi), p, "Q1_range")
        L("Q1 rentang fisik", p, n, f"[{lo}, {hi}]")

    # Q2 saturasi sensor
    for p, cap in SENSOR_CAP.items():
        n = flag(F, v[p] >= cap, p, "Q2_cap")
        L("Q2 saturasi sensor", p, n, f">= {cap}")

    # Q3 nol / di bawah DL
    DL = {}
    for p, rule in ZERO_RULE.items():
        z = v[p] == 0
        if rule == "invalid":
            n = flag(F, z, p, "Q3_zero_invalid")
            L("Q3 nol tidak valid", p, n)
        else:
            vc = v.loc[v[p] > 0, p].round(6).value_counts()
            vc = vc[vc >= DL_MIN_FREQ]
            DL[p] = float(vc.index.min()) if len(vc) else np.nan
            n = flag(F, z, p, "Q3_censored")
            v.loc[z, p] = DL[p] / 2
            L("Q3 di bawah DL (censored)", p, n, f"diganti DL/2 = {DL[p] / 2:g}")

    # Q4 harmonisasi satuan TDS
    if TDS_UNIT_FIX:
        ok = F["TDS"] == ""
        med = v[ok].groupby("station")["TDS"].median()
        st_gl = med[med < TDS_GL_MEDIAN_THRESHOLD].index
        m = v.station.isin(st_gl) & v.TDS.notna()
        v.loc[m, "TDS"] = v.loc[m, "TDS"] * 1000
        n = flag(F, m, "TDS", "Q4_unit_x1000")
        L("Q4 satuan TDS g/L→mg/L (ASUMSI)", "TDS", n, "stasiun: " + ", ".join(sorted(st_gl)))

    # Q5 flatline (abaikan nilai di/bawah DL)
    for p in cols:
        dl = DL.get(p, 0) or 0
        n_tot = 0
        skipped = []
        for s, g in v.groupby("station"):
            x = g[p]
            xs = x[x > dl * 1.0001].dropna()
            if len(xs) < 10:
                continue
            diffs = xs.diff().abs()
            res = diffs[diffs > 0].min()
            if pd.notna(res) and res / xs.median() > FLATLINE_MAX_RES:
                skipped.append(s)
                continue
            valid = x.notna() & (x > dl * 1.0001)
            grp = (x != x.shift()).cumsum()
            run = x.groupby(grp).transform("size")
            m = valid & (run >= FLATLINE_MIN_RUN)
            # hanya run hari berturut-turut
            n_tot += flag(F, m.reindex(v.index, fill_value=False), p, "Q5_flatline")
        L("Q5 sensor macet (flatline)", p, n_tot, f"run >= {FLATLINE_MIN_RUN}" +
          (f"; dilewati (resolusi kasar): {', '.join(skipped)}" if skipped else ""))

    def clean_mask(p):
        return F[p].eq("") | F[p].isin(["Q3_censored", "Q4_unit_x1000"])

    # Q6 anomali serentak lintas stasiun
    for p, ratio in COMMON_MODE.items():
        ok = clean_mask(p) & v[p].notna()
        stmed = v[ok].groupby("station")[p].median()
        r = v[p] / v.station.map(stmed)
        hit = ok & (r > ratio)
        by_date = pd.DataFrame({"date": v.date, "hit": hit, "act": ok}).groupby("date").sum()
        ev = by_date[(by_date.act >= COMMON_MODE_MIN_ST) &
                     (by_date.hit / by_date.act >= COMMON_MODE_FRAC)].index
        n = flag(F, hit & v.date.isin(ev), p, "Q6_common_mode")
        L("Q6 anomali serentak", p, n, f"{len(ev)} tanggal; >{ratio}× median stasiun")

    # Q7 periode drift / tak realistis
    for p, thr in DRIFT.items():
        n_tot = 0
        for s, g in v.groupby("station"):
            x = g.set_index("date")[p].where(clean_mask(p).loc[g.index].values)
            rm = x.rolling(f"{DRIFT_WINDOW}D", center=True, min_periods=3).median()
            m = pd.Series((rm > thr).values, index=g.index)
            n_tot += flag(F, m.reindex(v.index, fill_value=False), p, "Q7_drift")
        L("Q7 periode drift", p, n_tot, f"median {DRIFT_WINDOW} hari > {thr}")

    # Q8 konsistensi kimia
    n = flag(F, (v.BOD > v.COD) & v.BOD.notna() & v.COD.notna(), "BOD", "Q8_BOD>COD")
    L("Q8 BOD > COD", "BOD", n)
    T = v.Suhu.where(F.Suhu == "").fillna(DEFAULT_TEMP)
    n = flag(F, v.DO > DO_SAT_MAX * do_saturation(T), "DO", "Q8_DO_supersat")
    L("Q8 DO > 150% saturasi", "DO", n)

    # Q9 Hampel (log1p) per stasiun, hanya pada data yang lolos Q1–Q8
    for p in cols:
        n_tot = 0
        for s, g in v.groupby("station"):
            ok = clean_mask(p).loc[g.index]
            raw_x = pd.Series(g[p].where(ok).values, index=g["date"].values)
            ser = raw_x if p in HAMPEL_MIN_ABS else np.log1p(raw_x)
            med = ser.rolling(f"{HAMPEL_WINDOW}D", center=True, min_periods=5).median()
            mad = (ser - med).abs().rolling(f"{HAMPEL_WINDOW}D", center=True, min_periods=5).median()
            mz = 0.6745 * (ser - med) / mad.replace(0, np.nan)
            if p in HAMPEL_MIN_ABS:
                big = (ser - med).abs() > HAMPEL_MIN_ABS[p]
            else:
                medr = np.expm1(med)
                big = (raw_x - medr).abs() > HAMPEL_MIN_REL * medr.abs()
            m = pd.Series(((mz.abs() > HAMPEL_K) & big).values, index=g.index)
            n_tot += flag(F, m.reindex(v.index, fill_value=False), p, "Q9_hampel")
        L("Q9 outlier Hampel", p, n_tot, f"jendela {HAMPEL_WINDOW} hari, |z_mod|>{HAMPEL_K} & deviasi > " +
          (f"{HAMPEL_MIN_ABS[p]} (abs)" if p in HAMPEL_MIN_ABS else f"{int(HAMPEL_MIN_REL*100)}%"))

    # Q10 eksklusi manual
    for st, p, t0, t1 in MANUAL_EXCLUDE:
        m = (v.station == st) & v.date.between(pd.Timestamp(t0), pd.Timestamp(t1)) & v[p].notna()
        n = flag(F, m, p, "Q10_manual")
        L("Q10 eksklusi manual", p, n, f"{st} {t0}..{t1}")

    # Data bersih: buang semua flag kecuali Q3_censored dan Q4 (koreksi, bukan penolakan)
    clean = v.copy()
    for p in cols:
        bad = F[p].ne("") & ~F[p].str.fullmatch(r"(Q3_censored|Q4_unit_x1000)(;(Q3_censored|Q4_unit_x1000))*")
        clean.loc[bad, p] = np.nan
    F.columns = [c + "_flag" for c in F.columns]
    return clean, F, pd.DataFrame(log), DL


def compare_plot(raw, clean, outdir):
    cols = [p[0] for p in PARAMS.values()]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9))
    for ax, p in zip(axes.ravel(), cols):
        a, b = raw[p].dropna(), clean[p].dropna()
        a, b = a[a > 0], b[b > 0]
        bins = np.histogram_bin_edges(np.log10(pd.concat([a, b])), 50) if len(a) else 50
        ax.hist(np.log10(a), bins=bins, alpha=.5, label=f"sebelum n={len(raw[p].dropna())}")
        ax.hist(np.log10(b), bins=bins, alpha=.6, label=f"sesudah n={len(clean[p].dropna())}")
        ax.set_title(f"log10 {p}", fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("Distribusi sebelum vs sesudah QC")
    savefig(fig, outdir, "08_sebelum_vs_sesudah")

    ret = pd.DataFrame({"n_sebelum": raw[cols].notna().sum(), "n_sesudah": clean[cols].notna().sum()})
    ret["retensi_%"] = 100 * ret.n_sesudah / ret.n_sebelum
    by_st = (clean.groupby("station")[cols].count() / raw.groupby("station")[cols].count() * 100).round(1)
    by_st = by_st.loc[station_order(raw)]
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(by_st.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(by_st)), by_st.index)
    for i in range(by_st.shape[0]):
        for j in range(by_st.shape[1]):
            val = by_st.values[i, j]
            ax.text(j, i, "" if np.isnan(val) else f"{val:.0f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="% data dipertahankan"); ax.set_title("Retensi data per stasiun (%)")
    savefig(fig, outdir, "09_retensi_stasiun")
    return ret, by_st


def station_flag_plots(raw, clean, F, outdir):
    """Plot per stasiun: titik lolos (biru) vs ditolak QC (merah) - untuk inspeksi manual."""
    os.makedirs(outdir, exist_ok=True)
    for s in station_order(raw):
        idx = raw.index[raw.station == s]
        fig, axes = plt.subplots(len(TARGETS), 1, figsize=(12, 1.6 * len(TARGETS)), sharex=True)
        for ax, p in zip(axes, TARGETS):
            r, c = raw.loc[idx, p], clean.loc[idx, p]
            t = raw.loc[idx, "date"]
            rej = r.notna() & c.isna()
            ax.plot(t, c, ".", ms=2, color="tab:blue")
            ax.plot(t[rej], r[rej], "x", ms=3, color="tab:red")
            if p not in ("pH", "DO"):
                ax.set_yscale("symlog", linthresh=0.1)
            ax.set_ylabel(p, fontsize=8)
        axes[0].set_title(f"{s} – biru: lolos QC, merah: ditolak QC")
        fig.savefig(os.path.join(outdir, f"{s}.png"), dpi=110, bbox_inches="tight")
        plt.close(fig)


def html_report(out, raw, clean, log, ret, eda_b, eda_a, DL):
    def tbl(df, idx=True):
        return df.to_html(index=idx, float_format=lambda x: f"{x:,.3f}", border=0, classes="t")

    def img(key):
        return f'<img src="data:image/png;base64,{FIGS[key]}" style="max-width:100%">' if key in FIGS else ""

    names = ["01_ketersediaan", "02_cakupan_temporal", "03_histogram", "04_boxplot_stasiun",
             "05_musiman_bulanan", "06_korelasi", "07_deret_waktu"]
    side = "".join(
        f"<h3>{n[3:].replace('_', ' ').title()}</h3><div class='g'><div><b>Sebelum</b>{img('eda_sebelum/' + n)}</div>"
        f"<div><b>Sesudah</b>{img('eda_sesudah/' + n)}</div></div>" for n in names)
    rows_all8_b = int(raw[TARGETS].notna().all(axis=1).sum())
    rows_all8_a = int(clean[TARGETS].notna().all(axis=1).sum())
    html = f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<title>Laporan QC & EDA ONLIMO Kapuas</title><style>
body{{font-family:system-ui,sans-serif;max-width:1300px;margin:auto;padding:20px;color:#222}}
h1{{font-size:24px}} h2{{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:36px}}
.t{{border-collapse:collapse;font-size:12px}} .t td,.t th{{padding:3px 8px;border-bottom:1px solid #eee;text-align:right}}
.t th{{background:#f5f5f5}} .g{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.note{{background:#fff7e0;border-left:4px solid #e0a800;padding:8px 12px}}</style></head><body>
<h1>Laporan Kontrol Kualitas & EDA – ONLIMO Sungai Kapuas</h1>
<p>Periode {raw.date.min():%d %b %Y} – {raw.date.max():%d %b %Y} · {raw.station.nunique()} stasiun ·
{len(raw):,} baris stasiun-hari. Baris dengan 8 parameter target lengkap: {rows_all8_b:,} (sebelum) → {rows_all8_a:,} (sesudah).</p>
<div class="note">Q4 (konversi TDS ×1000) dan ambang Q6–Q7 adalah <b>asumsi</b> yang harus dikonfirmasi ke KLHK
(satuan & jenis sensor per generasi stasiun). Batas deteksi (DL) diambil dari nilai positif terkecil:
{json.dumps({k: round(v, 4) for k, v in DL.items()})}.</div>
<div class="note" style="margin-top:8px">Aturan otomatis tidak menangkap <b>drift landai</b> (kenaikan/penurunan
perlahan berminggu-minggu akibat biofouling). Periksa plot di folder <code>per_stasiun/</code> dan tandai
periode tersebut secara manual (lihat <code>MANUAL_EXCLUDE</code> di skrip).</div>
<h2>1. Ringkasan QC per langkah</h2>{tbl(log, False)}
<h2>2. Retensi data</h2>{tbl(ret)}{img('perbandingan/09_retensi_stasiun')}
{img('perbandingan/08_sebelum_vs_sesudah')}
<h2>3. Statistik deskriptif</h2><h3>Sebelum QC</h3>{tbl(eda_b['desc'])}<h3>Sesudah QC</h3>{tbl(eda_a['desc'])}
<h2>4. Partisi varians, efek generasi sensor, dan uji musim</h2>
<p>between_station_var_share = proporsi varians yang dijelaskan perbedaan antarstasiun.
MannWhitney_p_gen &lt; 0,05 berarti median gen1 dan gen2 berbeda nyata (indikasi efek sensor bila tidak dijelaskan lokasi).</p>
<h3>Sebelum</h3>{tbl(eda_b['vp'], False)}<h3>Sesudah</h3>{tbl(eda_a['vp'], False)}
<h2>5. EDA sebelum vs sesudah QC</h2>{side}
</body></html>"""
    with open(os.path.join(out, "laporan_qc_eda.html"), "w", encoding="utf-8") as f:
        f.write(html)

# ================================= MAIN =====================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="hasil_qc")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw = load(a.input)
    print(f"Data dibaca: {len(raw):,} baris, {raw.station.nunique()} stasiun")

    print("EDA sebelum QC ...")
    eda_b = eda(raw, os.path.join(a.out, "eda_sebelum"), "SEBELUM QC")

    print("Kontrol kualitas ...")
    clean, F, log, DL = qc(raw)
    log.to_csv(os.path.join(a.out, "ringkasan_qc.csv"), index=False)
    pd.concat([raw[["date", "station"]], F], axis=1).to_csv(os.path.join(a.out, "flag_qc.csv"), index=False)
    clean["season"] = season(clean.date.dt.month)
    clean.to_csv(os.path.join(a.out, "onlimo_bersih.csv"), index=False)

    print("EDA sesudah QC ...")
    eda_a = eda(clean, os.path.join(a.out, "eda_sesudah"), "SESUDAH QC")
    ret, by_st = compare_plot(raw, clean, os.path.join(a.out, "perbandingan"))
    ret.round(1).to_csv(os.path.join(a.out, "retensi_data.csv"))
    by_st.to_csv(os.path.join(a.out, "retensi_per_stasiun.csv"))

    station_flag_plots(raw, clean, F, os.path.join(a.out, "per_stasiun"))
    html_report(a.out, raw, clean, log, ret.round(1), eda_b, eda_a, DL)
    print(ret.round(1).to_string())
    print(f"Selesai. Lihat {a.out}/laporan_qc_eda.html")


if __name__ == "__main__":
    main()
