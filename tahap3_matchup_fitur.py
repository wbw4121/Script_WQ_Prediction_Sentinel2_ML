#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAHAP 3 – PENCOCOKAN (MATCHUP) & FEATURE ENGINEERING
====================================================
Masukan:
  --onlimo   onlimo_bersih.csv                     (keluaran skrip QC)
  --gee      folder berisi CSV ekspor GEE:
               MATCHUP_stasiun_CSPLUS.csv          (wajib)
               KOMPOSIT_stasiun_CSPLUS.csv         (validasi lebar & komposit)
               A_perscene_<TAHUN>_CSPLUS.csv       (prediksi Opsi A)
               B_komposit_semua_musim_CSPLUS.csv   (prediksi Opsi B)
               MATCHUP_stasiun_SCL.csv             (opsional, pembanding masker)
  --points   kapuas_points_gee.csv  (point_id, [segment, chain_km], longitude, latitude)

Langkah:
  3.1  Baca & hapus duplikat tile (stasiun/titik + tanggal -> n_pix terbanyak)
  3.2  Lebar sungai: estimasi dari luas air (inversi geometri lingkaran),
       validasi terhadap lebar lapangan, kelas lebar
  3.3  Pilih versi spektral per kelas lebar (tererosi vs tanpa erosi '_ne')
  3.4  QC reflektansi (nilai <= 0, residu awan/glint, MNDWI)
  3.5  Feature engineering: 12 kanal + 29 fitur turunan (Tabel S1 Zhang & Liu 2025)
       + 4 spasiotemporal (lat, lon, month_sin, month_cos)
       + perluasan Kapuas: ERA5 (lag/akumulasi), lebar, jarak alur, segmen
  3.6  Pencocokan dengan ONLIMO pada jendela ±0, ±1, ±2 hari (per target)
  3.7  Ringkasan jumlah pasangan + perbandingan masker CSPLUS vs SCL
  3.8  Peringkat Spearman fitur–target (EDA; seleksi final di dalam fold CV!)
  3.9  Set prediksi untuk 1.754 titik (Opsi A per citra, Opsi B komposit)

Penggunaan:
  python tahap3_matchup_fitur.py --onlimo hasil_qc/onlimo_bersih.csv \
      --gee GEE_Kapuas --points kapuas_points_gee.csv --out hasil_tahap3
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

# ============================== KONFIGURASI =================================
MASK = "CSPLUS"
TARGETS = ["TDS", "TSS", "DO", "Nitrat", "COD", "pH", "BOD", "Amonia"]
WINDOWS = [0, 1, 2]                 # jendela pencocokan (hari)
MIN_PIX = 5                         # piksel air murni & cerah minimum
R_WIDTH = 1000.0                    # radius estimasi lebar di GEE (m)

# Kelas lebar (m). Batas 100 m: ambang SWOT/Turcotte; 300 m: ditentukan dari data.
WIDTH_BINS = [0, 100, 300, np.inf]
WIDTH_LABELS = ["sempit (<100 m)", "sedang (100-300 m)", "lebar (>300 m)"]
NARROW_USE_NE = 100                 # lebar < ini -> pakai kolom tanpa erosi (_ne)

# QC reflektansi
VIS_MIN = 0.0                       # B2, B3, B4 harus > nilai ini
VIS_MAX = 0.30                      # B2 > ini -> residu awan/kabut/glint
MNDWI_MIN = 0.0                     # median MNDWI di buffer harus > ini
NEG_RULE = "drop"                   # 'drop' baris bila kanal visibel <= 0, atau 'clip'

# RedNIR_TempIndex TIDAK didefinisikan di Tabel S1. Asumsi (ubah bila ada info
# dari penulis): rasio normalisasi NIR–Red = (B8 - B4) / (B8 + B4).
INCLUDE_REDNIR_TEMPINDEX = True

# Musim (harus sama dengan skrip GEE & QC)
def season_name(ts):
    m, y = ts.month, ts.year
    if m in (4, 5):
        return f"TRANSISI_{y}"
    if m in (6, 7, 8, 9):
        return f"KEMARAU_{y}"
    return f"HUJAN_{y}_{y + 1}" if m >= 10 else f"HUJAN_{y - 1}_{y}"

# ============================ KONSTANTA S2 ==================================
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
WL = {"B1": 443, "B2": 490, "B3": 560, "B4": 665, "B5": 705, "B6": 740, "B7": 783,
      "B8": 842, "B8A": 865, "B9": 945, "B11": 1610, "B12": 2190}   # nm (pusat MSI)
MET = ["P_lag0", "P_lag1", "P_lag2", "P_lag3", "P_lag4", "P_lag5", "P_lag6", "P_lag7",
       "P_acc3", "P_acc7", "P_acc14", "P_acc30", "T2m", "T2m_mean7", "SSRD_MJ", "WS10",
       "EVAP_mm", "RO_acc7", "SM1"]
MET_SEASONAL = ["P_mean_mmday", "P_total_mm", "T2m_mean", "SSRD_MJ_mean", "RO_total_mm", "SM1_mean"]

# ============================== UTILITAS ====================================


def read_gee(path):
    d = pd.read_csv(path)
    d.columns = [c.strip() for c in d.columns]
    if "date" in d:
        d["date"] = pd.to_datetime(d["date"])
    return d


def width_from_area(area, R=R_WIDTH):
    """Inversi luas pita air (lebar W, melintang pusat) di dalam lingkaran radius R."""
    if not np.isfinite(area) or area <= 0:
        return np.nan
    full = np.pi * R ** 2
    if area >= 0.999 * full:
        return 2 * R                                  # jenuh: lebar >= diameter

    def f(W):
        h = W / 2
        return 2 * (R ** 2 * np.arcsin(h / R) + h * np.sqrt(R ** 2 - h ** 2)) - area
    return brentq(f, 1e-6, 2 * R - 1e-6)


def width_class(w):
    return pd.cut(w, WIDTH_BINS, labels=WIDTH_LABELS, right=False)


def dedupe(d, key):
    """Satu baris per (lokasi, tanggal): pilih tile dengan piksel valid terbanyak."""
    d = d.copy()
    d["_np"] = d[["n_pix", "n_pix_ne"]].max(axis=1)
    d = d.sort_values("_np", ascending=False).drop_duplicates([key, "date"])
    return d.drop(columns="_np").sort_values([key, "date"]).reset_index(drop=True)


def choose_version(d, width):
    """Kolom spektral final: _ne untuk sungai sempit, tererosi untuk lainnya.
    Bila versi pilihan < MIN_PIX, pakai versi lain jika memenuhi."""
    d = d.copy()
    narrow = width < NARROW_USE_NE
    use_ne = narrow & (d["n_pix_ne"] >= MIN_PIX)
    use_ne |= (~narrow) & (d["n_pix"] < MIN_PIX) & (d["n_pix_ne"] >= MIN_PIX)
    for b in BANDS + ["MNDWI"]:
        d[b] = np.where(use_ne, d[b + "_ne"], d[b])
    d["n_pix_used"] = np.where(use_ne, d["n_pix_ne"], d["n_pix"])
    d["versi_spektral"] = np.where(use_ne, "tanpa_erosi", "tererosi")
    d = d[d["n_pix_used"] >= MIN_PIX]
    return d.drop(columns=[c for c in d.columns if c.endswith("_ne")])


def refl_qc(d, log, label):
    n0 = len(d)
    vis = ["B2", "B3", "B4"]
    neg = (d[vis] <= VIS_MIN).any(axis=1)
    if NEG_RULE == "clip":
        d.loc[:, BANDS] = d[BANDS].clip(lower=1e-4)
        neg[:] = False
    bright = d["B2"] > VIS_MAX
    notwater = d["MNDWI"] <= MNDWI_MIN
    bad = neg | bright | notwater | d[BANDS].isna().any(axis=1)
    log.append({"set": label, "n_awal": n0, "visibel<=0": int(neg.sum()),
                "B2>maks (awan/glint)": int(bright.sum()), "MNDWI<=min": int(notwater.sum()),
                "kanal kosong": int(d[BANDS].isna().any(axis=1).sum()), "n_akhir": int((~bad).sum())})
    return d[~bad].copy()

# ========================= FEATURE ENGINEERING ==============================


def d1(d, a, b):
    """Turunan orde 1 dua titik: (R_a - R_b) / (λa - λb). Nama fitur: a_b_deriv."""
    return (d[a] - d[b]) / (WL[a] - WL[b])


def d2(d, a, b, c):
    """Turunan orde 2 di pita b (Tabel S1): (D1(b→c) - D1(a→b)) / (λc - λa)."""
    return ((d[c] - d[b]) / (WL[c] - WL[b]) - (d[b] - d[a]) / (WL[b] - WL[a])) / (WL[c] - WL[a])


def nd(x, y):
    return (x - y) / (x + y)


def build_features(d):
    """Tambahkan 45 fitur paper (+ perluasan) ke DataFrame. Kembalikan (df, grup)."""
    f = pd.DataFrame(index=d.index)
    # 12 kanal (nama mengikuti paper: B4_median, ...)
    for b in BANDS:
        f[f"{b}_median"] = d[b]
    # Turunan orde 1 (10)
    for a, b in [("B4", "B3"), ("B8", "B4"), ("B5", "B4"), ("B3", "B2"), ("B6", "B5"),
                 ("B11", "B8"), ("B2", "B1"), ("B12", "B11"), ("B8", "B6")]:
        f[f"{a}_{b}_deriv"] = d1(d, a, b)
    if INCLUDE_REDNIR_TEMPINDEX:
        f["RedNIR_TempIndex"] = nd(d["B8"], d["B4"])       # ASUMSI, lihat konfigurasi
    # Turunan orde 2 (5)
    for a, b, c in [("B3", "B4", "B5"), ("B4", "B5", "B6"), ("B5", "B6", "B7"),
                    ("B2", "B3", "B4"), ("B8", "B11", "B12")]:
        f[f"{a}_{b}_{c}_deriv2"] = d2(d, a, b, c)
    # Rasio (7, termasuk CDOM_Index)
    for a, b in [("B2", "B3"), ("B3", "B4"), ("B4", "B3"), ("B4", "B8"), ("B8", "B4"), ("B8", "B11")]:
        f[f"{a}_{b}_ratio"] = d[a] / d[b]
    f["CDOM_Index"] = d["B2"] / d["B3"]
    # Indeks umum (7)
    f["NDWI"] = nd(d["B3"], d["B8"])
    f["NDSIA"] = nd(d["B3"], d["B11"])
    f["Chlorophyll_index"] = nd(d["B5"], d["B4"])
    f["MTI"] = nd(d["B4"], d["B3"])
    f["SWSI"] = nd(d["B8A"], d["B11"])
    f["EVI"] = 2.5 * (d["B8"] - d["B4"]) / (d["B8"] + 6 * d["B4"] - 7.5 * d["B2"] + 1)
    f["Slope_400_500"] = (d["B3"] - d["B2"]) / (WL["B3"] - WL["B2"])
    # Spasiotemporal (4)
    f["lat"], f["lon"] = d["lat"], d["lon"]
    m = d["date"].dt.month if "date" in d else d["month"]
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)
    f = f.replace([np.inf, -np.inf], np.nan)

    groups = {
        "spektral_kanal": [c for c in f if c.endswith("_median")],
        "spektral_turunan": [c for c in f if c.endswith(("_deriv", "_deriv2", "_ratio"))
                             or c in ("CDOM_Index", "NDWI", "NDSIA", "Chlorophyll_index", "MTI",
                                      "SWSI", "EVI", "Slope_400_500", "RedNIR_TempIndex")],
        "spasial": ["lat", "lon"],
        "temporal": ["month_sin", "month_cos"],
    }
    # Perluasan Kapuas
    met = [c for c in MET + MET_SEASONAL if c in d]
    for c in met:
        f[c] = d[c]
    groups["meteorologi"] = met
    ext = [c for c in ["width_est_m", "chain_km", "segment"] if c in d]
    for c in ext:
        f[c] = d[c]
    groups["morfologi_alur"] = ext
    return f, groups

# ============================ PENCOCOKAN ====================================


def match(sat, ons, k):
    """Untuk tiap baris citra, ambil nilai in situ terdekat (|Δt|<=k hari) per target."""
    out = sat.copy()
    ons = ons.set_index(["station", "date"]).sort_index()
    for t in TARGETS:
        vals = np.full(len(out), np.nan)
        dts = np.full(len(out), np.nan)
        for off in sorted(range(-k, k + 1), key=abs):     # 0, -1, +1, -2, +2
            need = np.isnan(vals)
            if not need.any():
                break
            key = pd.MultiIndex.from_arrays([out["station"].values[need],
                                             (out["date"] + pd.Timedelta(days=off)).values[need]])
            v = ons[t].reindex(key).values
            idx = np.where(need)[0]
            ok = ~np.isnan(v)
            vals[idx[ok]] = v[ok]
            dts[idx[ok]] = off
        out[t] = vals
        out[f"dt_{t}"] = dts
    return out

# ================================= MAIN =====================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onlimo", required=True)
    ap.add_argument("--gee", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", default="hasil_tahap3")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    G = lambda name: os.path.join(a.gee, name)
    qclog = []

    # ---------- 3.1 baca ----------
    ons = pd.read_csv(a.onlimo, parse_dates=["date"])
    st_meta = ons.groupby("station")[["lat", "lon", "width_m", "gen"]].first()
    pts = pd.read_csv(a.points, sep=None, engine="python")
    pts = pts.rename(columns={"longitude": "lon", "latitude": "lat"})

    mu = read_gee(G(f"MATCHUP_stasiun_{MASK}.csv")).rename(columns={"STASIUN": "station"})
    n_raw = len(mu)
    mu = dedupe(mu, "station")
    print(f"Matchup GEE: {n_raw} baris -> {len(mu)} setelah hapus duplikat tile")

    # Stasiun -> titik interpolasi terdekat (untuk segment & chain_km)
    def nearest_point(lat, lon):
        dd = (pts.lat - lat) ** 2 + ((pts.lon - lon) * np.cos(np.radians(lat))) ** 2
        return pts.loc[dd.idxmin()]
    for s, r in st_meta.iterrows():
        npnt = nearest_point(r.lat, r.lon)
        for c in ["segment", "chain_km"]:
            if c in pts:
                st_meta.loc[s, c] = npnt[c]

    # ---------- 3.2 lebar sungai ----------
    width_tbl = None
    kpath = G(f"KOMPOSIT_stasiun_{MASK}.csv")
    if os.path.exists(kpath):
        ks = read_gee(kpath).rename(columns={"STASIUN": "station"})
        ks["width_inv_m"] = ks["water_area_m2"].apply(width_from_area)
        width_tbl = ks.groupby("station").agg(width_lapangan_m=("lebar_m", "first"),
                                              width_est_median_m=("width_inv_m", "median"),
                                              width_est_iqr_m=("width_inv_m", lambda x: x.quantile(.75) - x.quantile(.25)),
                                              n_musim=("width_inv_m", "count"))
        width_tbl["galat_m"] = width_tbl.width_est_median_m - width_tbl.width_lapangan_m
        width_tbl["galat_%"] = 100 * width_tbl.galat_m / width_tbl.width_lapangan_m
        width_tbl.round(1).to_csv(os.path.join(a.out, "validasi_lebar_stasiun.csv"))
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(width_tbl.width_lapangan_m, width_tbl.width_est_median_m)
        for s, r in width_tbl.iterrows():
            ax.annotate(s.replace("KLHK", ""), (r.width_lapangan_m, r.width_est_median_m), fontsize=7)
        lim = [0, max(width_tbl.max(numeric_only=True)[["width_lapangan_m", "width_est_median_m"]]) * 1.1]
        ax.plot(lim, lim, "k--", lw=.8); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Lebar lapangan (m)"); ax.set_ylabel("Lebar estimasi S2 (median musim, m)")
        mae = width_tbl.galat_m.abs().mean()
        ax.set_title(f"Validasi lebar sungai (MAE = {mae:.0f} m)")
        fig.savefig(os.path.join(a.out, "validasi_lebar_stasiun.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        st_meta["width_est_m"] = width_tbl.width_est_median_m
        print(f"Validasi lebar: MAE {mae:.0f} m")
    else:
        st_meta["width_est_m"] = st_meta["width_m"]
        print("KOMPOSIT_stasiun tidak ada: width_est_m = lebar lapangan")
    st_meta["kelas_lebar"] = width_class(st_meta["width_m"])

    mu = mu.join(st_meta[["lat", "lon", "width_m", "gen", "width_est_m", "kelas_lebar"] +
                         [c for c in ["segment", "chain_km"] if c in st_meta]], on="station")

    # ---------- 3.3 versi spektral & 3.4 QC reflektansi ----------
    mu = choose_version(mu, mu["width_m"])
    mu = refl_qc(mu, qclog, "matchup_stasiun")
    mu["season"] = mu["date"].apply(season_name)
    mu["month"] = mu["date"].dt.month

    # ---------- 3.5 fitur ----------
    F, groups = build_features(mu)
    meta_cols = ["station", "date", "season", "month", "gen", "width_m", "kelas_lebar",
                 "versi_spektral", "n_pix_used", "cs", "tile", "sensor", "sza", "scene_cloud"]
    base = pd.concat([mu[[c for c in meta_cols if c in mu]], F], axis=1)
    with open(os.path.join(a.out, "grup_fitur.json"), "w") as fh:
        json.dump(groups, fh, indent=2)
    n_paper = sum(len(groups[g]) for g in ["spektral_kanal", "spektral_turunan", "spasial", "temporal"])
    print(f"Fitur paper: {n_paper} | total fitur: {sum(len(v) for v in groups.values())}")

    # ---------- 3.6 pencocokan ----------
    summ = []
    for k in WINDOWS:
        ds = match(base, ons[["station", "date"] + TARGETS], k)
        ds = ds[ds[TARGETS].notna().any(axis=1)]
        ds.to_csv(os.path.join(a.out, f"dataset_latih_w{k}.csv"), index=False)
        for t in TARGETS:
            sub = ds[ds[t].notna()]
            summ.append({"jendela_hari": k, "target": t, "n_pasangan": len(sub),
                         "n_stasiun": sub.station.nunique(),
                         "n_sempit": int((sub.kelas_lebar == WIDTH_LABELS[0]).sum()),
                         "n_sedang": int((sub.kelas_lebar == WIDTH_LABELS[1]).sum()),
                         "n_lebar": int((sub.kelas_lebar == WIDTH_LABELS[2]).sum()),
                         "n_hujan": int(sub.season.str.startswith("HUJAN").sum()),
                         "n_transisi": int(sub.season.str.startswith("TRANSISI").sum()),
                         "n_kemarau": int(sub.season.str.startswith("KEMARAU").sum())})
        print(f"Jendela ±{k} hari: {len(ds)} baris citra–stasiun dengan ≥1 target")
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(a.out, "ringkasan_pasangan.csv"), index=False)

    # Plot jumlah pasangan
    piv = summ.pivot(index="target", columns="jendela_hari", values="n_pasangan").loc[TARGETS]
    ax = piv.plot.bar(figsize=(8, 4))
    ax.set_ylabel("jumlah pasangan"); ax.set_title(f"Jumlah pasangan citra–in situ per target ({MASK})")
    ax.legend(title="jendela ±hari")
    plt.savefig(os.path.join(a.out, "jumlah_pasangan.png"), dpi=130, bbox_inches="tight"); plt.close()

    w0 = pd.read_csv(os.path.join(a.out, "dataset_latih_w0.csv"), parse_dates=["date"])
    per_st = w0.groupby("station")[TARGETS].count()
    per_st.to_csv(os.path.join(a.out, "pasangan_per_stasiun_w0.csv"))

    # ---------- 3.7 CSPLUS vs SCL ----------
    spath = G("MATCHUP_stasiun_SCL.csv")
    if os.path.exists(spath):
        sc = dedupe(read_gee(spath).rename(columns={"STASIUN": "station"}), "station")
        sc = sc.join(st_meta[["width_m"]], on="station")
        sc = choose_version(sc, sc["width_m"]).join(st_meta[["lat", "lon"]], on="station")
        sc = refl_qc(sc, qclog, "matchup_stasiun_SCL")
        cmp_ = pd.DataFrame({"n_citra_CSPLUS": mu.groupby("station").size(),
                             "n_citra_SCL": sc.groupby("station").size()}).fillna(0).astype(int)
        cmp_["selisih_%"] = 100 * (cmp_.n_citra_SCL - cmp_.n_citra_CSPLUS) / cmp_.n_citra_CSPLUS
        both = mu.merge(sc, on=["station", "date"], suffixes=("_cs", "_scl"))
        cmp_.loc["TOTAL"] = [len(mu), len(sc), 100 * (len(sc) - len(mu)) / max(len(mu), 1)]
        cmp_.round(1).to_csv(os.path.join(a.out, "banding_masker_CSPLUS_SCL.csv"))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, b in zip(axes, ["B2", "B4", "B8"]):
            ax.hist(mu[b], bins=60, alpha=.5, label=f"CSPLUS n={len(mu)}", density=True)
            ax.hist(sc[b], bins=60, alpha=.5, label=f"SCL n={len(sc)}", density=True)
            ax.set_title(f"{b} (tanggal sama: n={len(both)})"); ax.legend(fontsize=7)
        fig.suptitle("Sebaran reflektansi: Cloud Score+ vs SCL")
        fig.savefig(os.path.join(a.out, "banding_masker_CSPLUS_SCL.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Banding masker: CSPLUS {len(mu)} vs SCL {len(sc)} citra–stasiun")

    # ---------- 3.8 peringkat Spearman (EDA) ----------
    feats = [c for v in groups.values() for c in v if c != "segment"]
    rows = []
    for t in TARGETS:
        sub = w0[w0[t].notna()]
        if len(sub) < 10:
            continue
        rho = sub[feats].corrwith(sub[t], method="spearman")
        r = pd.DataFrame({"target": t, "fitur": rho.index, "rho": rho.values, "abs_rho": rho.abs().values})
        r = r.sort_values("abs_rho", ascending=False)
        r["peringkat"] = np.arange(1, len(r) + 1)
        r["grup"] = r.fitur.map({c: g for g, v in groups.items() for c in v})
        for q, nm in [(.75, "top25"), (.50, "top50"), (.25, "top75")]:
            r[nm] = r.abs_rho >= r.abs_rho.quantile(q)
        rows.append(r)
    rk = pd.concat(rows)
    rk.round(4).to_csv(os.path.join(a.out, "peringkat_spearman_w0.csv"), index=False)
    top = rk[rk.peringkat <= 10].pivot(index="peringkat", columns="target", values="fitur")
    top.to_csv(os.path.join(a.out, "top10_fitur_per_target_w0.csv"))
    hm = rk.pivot(index="fitur", columns="target", values="rho").reindex(columns=TARGETS)
    hm = hm.loc[hm.abs().max(axis=1).sort_values(ascending=False).index[:40]]
    fig, ax = plt.subplots(figsize=(8, 11))
    im = ax.imshow(hm.values, cmap="RdBu_r", vmin=-.6, vmax=.6, aspect="auto")
    ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=45, ha="right")
    ax.set_yticks(range(hm.shape[0]), hm.index, fontsize=7)
    fig.colorbar(im, label="Spearman ρ"); ax.set_title("40 fitur dengan |ρ| tertinggi (±0 hari)")
    fig.savefig(os.path.join(a.out, "heatmap_spearman_w0.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---------- 3.9 set prediksi titik interpolasi ----------
    pmeta = pts.set_index("point_id")
    bpath = G(f"B_komposit_semua_musim_{MASK}.csv")
    pw = None
    if os.path.exists(bpath):
        bk = read_gee(bpath)
        bk["width_est_m"] = bk["water_area_m2"].apply(width_from_area)
        pw = bk.groupby("point_id")["width_est_m"].median()
        bk = bk.drop(columns=[c for c in ["segment", "chain_km"] if c in bk])
        bk = bk.join(pmeta[["lat", "lon"] + [c for c in ["segment", "chain_km"] if c in pmeta]], on="point_id")
        bk = choose_version(bk.rename(columns={"n_obs": "n_pix", "n_obs_ne": "n_pix_ne"}), bk["width_est_m"])
        bk = refl_qc(bk, qclog, "B_komposit_titik")
        # bulan representatif musim (titik tengah) untuk month_sin/cos
        mid = {"HUJAN": 1, "TRANSISI": 5, "KEMARAU": 7.5}
        bk["month"] = bk["season"].str.split("_").str[0].map(mid)
        bk["kelas_lebar"] = width_class(bk["width_est_m"])
        FB, _ = build_features(bk)
        outB = pd.concat([bk[["point_id", "season", "kelas_lebar", "versi_spektral", "n_pix_used"]], FB], axis=1)
        outB.to_csv(os.path.join(a.out, "prediksi_B_komposit_fitur.csv.gz"), index=False)
        print(f"Opsi B: {len(outB)} baris titik–musim")

    afiles = sorted(glob.glob(G(f"A_perscene_*_{MASK}.csv")))
    if afiles:
        A = pd.concat([read_gee(f) for f in afiles], ignore_index=True)
        A = dedupe(A, "point_id")
        A = A.drop(columns=[c for c in ["segment", "chain_km"] if c in A])
        A = A.join(pmeta[["lat", "lon"] + [c for c in ["segment", "chain_km"] if c in pmeta]], on="point_id")
        A["width_est_m"] = A["point_id"].map(pw) if pw is not None else np.nan
        A = choose_version(A, A["width_est_m"].fillna(NARROW_USE_NE))
        A = refl_qc(A, qclog, "A_perscene_titik")
        A["season"] = A["date"].apply(season_name)
        A["kelas_lebar"] = width_class(A["width_est_m"])
        FA, _ = build_features(A)
        outA = pd.concat([A[["point_id", "date", "season", "kelas_lebar", "versi_spektral", "n_pix_used"]], FA], axis=1)
        outA.to_csv(os.path.join(a.out, "prediksi_A_perscene_fitur.csv.gz"), index=False)
        cov = outA.groupby(["season"]).point_id.nunique().rename("titik_tercakup")
        cov.to_csv(os.path.join(a.out, "cakupan_titik_per_musim_A.csv"))
        print(f"Opsi A: {len(outA)} baris titik–citra dari {len(afiles)} file")
    if pw is not None:
        pw.rename("width_est_m").to_frame().assign(kelas_lebar=lambda x: width_class(x.width_est_m)) \
          .to_csv(os.path.join(a.out, "lebar_titik_interpolasi.csv"))

    pd.DataFrame(qclog).to_csv(os.path.join(a.out, "qc_reflektansi.csv"), index=False)
    print(summ[summ.jendela_hari == 0].to_string(index=False))
    print(f"Selesai -> {a.out}/")


if __name__ == "__main__":
    main()
