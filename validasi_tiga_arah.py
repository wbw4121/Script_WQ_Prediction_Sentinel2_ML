#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VALIDASI TIGA ARAH: MODEL (citra + RF) <-> ONLIMO <-> LABORATORIUM (pemantauan manual)
======================================================================================
1. Model vs ONLIMO   : prediksi out-of-fold (validasi silang acak 5-lipat, seed 42) di 16 stasiun,
                       diringkas per parameter, per stasiun, per musim, dan per kelas lebar.
2. ONLIMO vs lab     : sampel lab yang berada <= R km dari stasiun ONLIMO terdekat, ONLIMO +-1 hari.
3. Model vs lab      : model diterapkan pada fitur citra (per scene) di titik jaringan terdekat
                       situs lab (near_point_id), citra +-W hari dari tanggal sampling lab.
                       Bila ada data latih ONLIMO di dekat situs (<= R km, +-W hari), dipakai model
                       lipatan yang MENAHAN baris itu (setara out-of-fold), selain itu model penuh.
4. Subset tripel     : sampel yang punya ketiga nilai -> ketiga perbandingan pada sampel yang sama.
5. Kurva belajar     : R2 validasi silang terhadap porsi data latih (20–100%).

Metrik: n, bias rerata (A-B), bias median, PBIAS (%), rasio median A/B, MAE, RMSE, rho Spearman.
Arah bias selalu "A terhadap B": nilai positif berarti A lebih tinggi dari B.

Butuh tahap5_pemodelan.py di folder yang sama.

Contoh:
  python validasi_tiga_arah.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json \
     --kombinasi hasil_tahap5acak_normal/semua_kombinasi.csv --onlimo hasil_qc/onlimo_bersih.csv \
     --lab manual_kapuas_terpilih.csv --kategori hasil_kroscek/kategori_sampel.csv \
     --scene hasil_tahap3/prediksi_A_perscene_fitur.csv.gz --out hasil_validasi
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tahap5_pemodelan as t5

warnings.filterwarnings("ignore")
TARGETS = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
SATUAN = {"pH": "", "DO": "mg/L", "TDS": "mg/L", "COD": "mg/L", "BOD": "mg/L", "TSS": "mg/L",
          "Nitrat": "mg/L", "Amonia": "mg/L"}
QMAP = {"25%": 0.75, "50%": 0.50, "75%": 0.25, None: None, "semua": None}
BAWAAN = {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.5}
WARNA = {"Model vs ONLIMO": "#0B4A9E", "ONLIMO vs lab": "#C2410C", "Model vs lab": "#15803D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False})


def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 +
                                        np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


def musim(m):
    return np.where(np.isin(m, [6, 7, 8, 9]), "kemarau", np.where(np.isin(m, [4, 5]), "transisi", "hujan"))


def kelas_lebar(w):
    return np.where(w < 100, "sempit (<100 m)", np.where(w <= 300, "sedang (100–300 m)", "lebar (>300 m)"))


def metrik(a, b, r2=False):
    """a = nilai yang dinilai (mis. model), b = acuan (mis. lab)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n == 0:
        return {"n": 0}
    d = a - b
    pos = b > 0
    out = {"n": n, "rerata_A": a.mean(), "rerata_B": b.mean(), "bias_rerata": d.mean(), "bias_median": np.median(d),
           "PBIAS_%": 100 * d.sum() / b.sum() if b.sum() != 0 else np.nan,
           "rasio_median_A/B": np.median(a[pos] / b[pos]) if pos.any() else np.nan,
           "MAE": np.abs(d).mean(), "RMSE": np.sqrt((d ** 2).mean()),
           "rho_spearman": stats.spearmanr(a, b)[0] if n >= 5 else np.nan}
    if r2:
        out["R2"] = r2_score(b, a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset_latih_w1.csv (pasangan citra–ONLIMO)")
    ap.add_argument("--groups", required=True, help="grup_fitur.json")
    ap.add_argument("--kombinasi", required=True, help="semua_kombinasi.csv tahap 5 (protokol acak)")
    ap.add_argument("--onlimo", required=True, help="onlimo_bersih.csv (data harian setelah QC)")
    ap.add_argument("--lab", required=True, help="manual_kapuas_terpilih.csv")
    ap.add_argument("--scene", required=True, help="prediksi_A_perscene_fitur.csv.gz (fitur citra per titik jaringan)")
    ap.add_argument("--kategori", default=None, help="kategori_sampel.csv dari kroscek_titik_manual.py (opsional)")
    ap.add_argument("--cfg", default="M2", choices=["M0", "M1", "M2"], help="konfigurasi fitur model (bawaan M2)")
    ap.add_argument("--window", type=int, default=1, help="selisih hari maks citra–sampel lab (bawaan 1)")
    ap.add_argument("--window-onlimo", type=int, default=1, help="selisih hari maks ONLIMO–sampel lab (bawaan 1)")
    ap.add_argument("--radius", type=float, default=3.0, help="jarak maks situs lab–stasiun ONLIMO, km (bawaan 3)")
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--no-lc", action="store_true", help="lewati kurva belajar")
    ap.add_argument("--lc-repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="hasil_validasi")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---------------- data & konfigurasi fitur (sama dengan seminar_8param.py) ----------------
    df = pd.read_csv(a.data, parse_dates=["date"])
    G = json.load(open(a.groups))
    spek = [c for c in G["spektral_kanal"] + G["spektral_turunan"] if c in df]
    lokasi = G["spasial"] + [c for c in ["width_est_m", "chain_km"] if c in df]
    meteo = [c for c in G["meteorologi"] if c in df]
    temporal = G["temporal"]
    CFG = {"M0": lokasi + temporal, "M1": lokasi + temporal + meteo, "M2": lokasi + temporal + meteo + spek}
    feats = CFG[a.cfg]
    K = pd.read_csv(a.kombinasi)

    on = pd.read_csv(a.onlimo, parse_dates=["date"])
    st = on.groupby("station")[["lat", "lon"]].first()
    lab = pd.read_csv(a.lab, parse_dates=["date"])
    if a.kategori and os.path.exists(a.kategori):
        kat = pd.read_csv(a.kategori, parse_dates=["date"])
        lab = lab.merge(kat, on=["site_id", "date"], how="left")
    else:
        lab["kategori"] = "semua"
    lab["kelompok"] = np.where(lab.kategori.astype(str).str.startswith("Kapuas"), "Kapuas utama/delta", "anak sungai")

    # ---------------- fitur citra di titik lab ----------------
    pts = set(lab.near_point_id.unique())
    usecols = ["point_id", "date"] + [c for c in feats if c not in ("month_sin", "month_cos")]
    parts = []
    for ch in pd.read_csv(a.scene, usecols=lambda c: c in set(usecols) | {"month_sin", "month_cos", "month"},
                          parse_dates=["date"], chunksize=200_000):
        parts.append(ch[ch.point_id.isin(pts)])
    sc = pd.concat(parts, ignore_index=True)
    if "month_sin" not in sc:
        mm = sc.date.dt.month
        sc["month_sin"], sc["month_cos"] = np.sin(2 * np.pi * mm / 12), np.cos(2 * np.pi * mm / 12)
    miss = [c for c in feats if c not in sc]
    if miss:
        raise SystemExit(f"Kolom fitur tidak ada di --scene: {miss}")

    rec = []
    for i, r in lab.iterrows():
        s = sc[sc.point_id == r.near_point_id]
        dt = (s.date - r.date).dt.days
        s = s[dt.abs() <= a.window]
        row = {"idx": i, "scene_date": pd.NaT, "dt_citra": np.nan}
        if len(s):
            j = (s.date - r.date).dt.days.abs().sort_values(kind="stable").index[0]
            row.update({"scene_date": s.loc[j, "date"], "dt_citra": (s.loc[j, "date"] - r.date).days, "_j": j})
        # stasiun ONLIMO terdekat
        dk = hav(r.lat, r.lon, st.lat.values, st.lon.values)
        k = int(np.argmin(dk))
        row.update({"stasiun_terdekat": st.index[k], "jarak_stasiun_km": dk[k]})
        rec.append(row)
    R = pd.DataFrame(rec).set_index("idx")
    lab = lab.join(R)
    lab["dekat_stasiun"] = lab.jarak_stasiun_km <= a.radius

    # ONLIMO untuk sampel lab (stasiun terdekat dalam radius)
    for t in TARGETS:
        lab[t + "_onl"] = np.nan
    for i, r in lab[lab.dekat_stasiun].iterrows():
        o = on[(on.station == r.stasiun_terdekat) & ((on.date - r.date).dt.days.abs() <= a.window_onlimo)]
        for t in TARGETS:
            lab.loc[i, t + "_onl"] = o[t].mean() if len(o) else np.nan

    # ---------------- model per parameter ----------------
    oof_rows, ringkas, strata, lc_rows = [], [], [], []
    Xlab = sc.loc[lab["_j"].dropna().astype(int), feats] if "_j" in lab else None
    for t in a.targets:
        d = df[df[t].notna()].reset_index(drop=True)
        y = d[t].values.astype(float)
        rf_row = K[(K.target == t) & (K.algoritme == "RF") & (K.konfigurasi == "M2")].sort_values("r2", ascending=False)
        params, sub = (json.loads(rf_row.params.iloc[0]), rf_row.subset.iloc[0]) if len(rf_row) else (dict(BAWAAN), "50%")
        q = QMAP.get(sub) if a.cfg == "M2" else None
        mk = lambda: t5.fixed_pipe("RF", q, params, len(feats))
        splits = list(KFold(5, shuffle=True, random_state=a.seed).split(d))
        p = np.full(len(y), np.nan)
        fold = np.full(len(y), -1)
        models = []
        for k, (tr, te) in enumerate(splits):
            m = mk().fit(d.loc[tr, feats], y[tr])
            p[te] = np.ravel(m.predict(d.loc[te, feats]))
            fold[te] = k
            models.append(m)
        full = mk().fit(d[feats], y)
        d["pred"], d["fold"] = p, fold
        oof_rows.append(d[["station", "date", "width_m"] if "width_m" in d else ["station", "date"]]
                        .assign(target=t, obs=y, pred=p))
        ringkas.append({"param": t, "perbandingan": "Model vs ONLIMO", "set": "semua data latih (OOF)",
                        **metrik(p, y, r2=True)})
        # strata
        d["musim"] = musim(d.date.dt.month)
        wcol = "width_est_m" if "width_est_m" in d else "width_m"
        d["kelas_lebar"] = kelas_lebar(d[wcol])
        for col in ["station", "musim", "kelas_lebar"]:
            for g, x in d.groupby(col):
                strata.append({"param": t, "strata": col, "kelompok": g, **metrik(x.pred, x[t], r2=len(x) > 5)})

        # prediksi di titik lab
        lab[t + "_model"], lab[t + "_sumber_model"] = np.nan, ""
        for i, r in lab[lab.scene_date.notna()].iterrows():
            xi = sc.loc[[int(r["_j"])], feats]
            near = d[(d.station.isin(st.index[hav(r.lat, r.lon, st.lat.values, st.lon.values) <= a.radius])) &
                     ((d.date - r.date).dt.days.abs() <= a.window)]
            if len(near):
                k = int(near.iloc[(near.date - r.date).dt.days.abs().argsort().iloc[0]].fold)
                lab.loc[i, t + "_model"] = float(np.ravel(models[k].predict(xi))[0])
                lab.loc[i, t + "_sumber_model"] = "lipatan (stasiun dekat ditahan)"
            else:
                lab.loc[i, t + "_model"] = float(np.ravel(full.predict(xi))[0])
                lab.loc[i, t + "_sumber_model"] = "model penuh"

        L = lab
        ringkas.append({"param": t, "perbandingan": "ONLIMO vs lab", "set": f"lab <= {a.radius:g} km dari stasiun",
                        **metrik(L[t + "_onl"], L[t])})
        ringkas.append({"param": t, "perbandingan": "Model vs lab", "set": "semua sampel lab dengan citra",
                        **metrik(L[t + "_model"], L[t])})
        for g, x in L.groupby("kelompok"):
            ringkas.append({"param": t, "perbandingan": "Model vs lab", "set": f"kelompok: {g}",
                            **metrik(x[t + "_model"], x[t])})
        tri = L[[t, t + "_onl", t + "_model"]].dropna()
        for nm, A, B in [("Model vs ONLIMO", t + "_model", t + "_onl"), ("ONLIMO vs lab", t + "_onl", t),
                         ("Model vs lab", t + "_model", t)]:
            ringkas.append({"param": t, "perbandingan": nm, "set": "subset tripel (ketiganya ada)",
                            **metrik(tri[A], tri[B])})

        # kurva belajar
        if not a.no_lc:
            for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
                sc_r2 = []
                for rep in range(a.lc_repeats):
                    rng = np.random.default_rng(a.seed + rep)
                    for tr, te in splits:
                        trs = rng.choice(tr, max(int(round(frac * len(tr))), 20), replace=False) if frac < 1 else tr
                        m = mk().fit(d.loc[trs, feats], y[trs])
                        sc_r2.append(r2_score(y[te], np.ravel(m.predict(d.loc[te, feats]))))
                    if frac == 1.0:
                        break
                lc_rows.append({"param": t, "porsi_latih": frac, "n_latih_rerata": int(frac * len(d) * 0.8),
                                "R2_rerata": np.mean(sc_r2), "R2_sd": np.std(sc_r2)})
        print(f"{t}: OOF R2={r2_score(y, p):.2f} | lab dgn citra={lab[t + '_model'].notna().sum()} "
              f"| lab dgn ONLIMO={lab[t + '_onl'].notna().sum()} | tripel={len(tri)}", flush=True)

    # ---------------- simpan ----------------
    S = pd.DataFrame(ringkas)
    S.to_csv(f"{a.out}/validasi_tiga_arah_ringkasan.csv", index=False)
    pd.DataFrame(strata).to_csv(f"{a.out}/model_vs_onlimo_per_strata.csv", index=False)
    pd.concat(oof_rows).to_csv(f"{a.out}/prediksi_oof_model_vs_onlimo.csv", index=False)
    keep = ["site_id", "nama", "sungai", "kategori", "kelompok", "date", "lat", "lon", "near_point_id", "scene_date",
            "dt_citra", "stasiun_terdekat", "jarak_stasiun_km"]
    cols = keep + sum([[t, t + "_onl", t + "_model", t + "_sumber_model"] for t in a.targets], [])
    lab[[c for c in cols if c in lab]].to_csv(f"{a.out}/pasangan_lab_onlimo_model.csv", index=False)
    if lc_rows:
        pd.DataFrame(lc_rows).to_csv(f"{a.out}/kurva_belajar.csv", index=False)

    # ---------------- gambar 1: posisi validitas (rasio median) ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, (judul, setmap) in zip(axes, [
        ("Semua pasangan yang tersedia", {"Model vs ONLIMO": "semua data latih (OOF)",
                                          "ONLIMO vs lab": f"lab <= {a.radius:g} km dari stasiun",
                                          "Model vs lab": "semua sampel lab dengan citra"}),
        ("Subset tripel (sampel yang sama)", {k: "subset tripel (ketiganya ada)" for k in WARNA})]):
        for k, (nm, setn) in enumerate(setmap.items()):
            x = S[(S.perbandingan == nm) & (S.set == setn)].set_index("param").reindex(a.targets)
            yy = np.arange(len(a.targets)) + (k - 1) * 0.25
            v = x["rasio_median_A/B"].clip(1 / 64, 64)
            ax.scatter(v, yy, color=WARNA[nm], s=28, label=nm, zorder=3)
            for yi, vi, n in zip(yy, v, x.n):
                if np.isfinite(vi):
                    ax.text(vi * 1.12, yi, f"n={int(n)}", va="center", fontsize=6.5, color=WARNA[nm])
        ax.axvline(1, color="0.4", lw=0.8, ls="--")
        ax.axvspan(0.8, 1.25, color="0.92", zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(1 / 64, 64)
        ax.set_xticks([1 / 32, 1 / 8, 1 / 2, 1, 2, 8, 32])
        ax.set_xticklabels(["1/32", "1/8", "1/2", "1", "2", "8", "32"])
        ax.set_title(judul, fontsize=9.5)
        ax.set_xlabel("Rasio median A/B (1 = tanpa bias; area abu = ±25%)")
        ax.grid(axis="x", color="0.9", lw=0.6)
    axes[0].set_yticks(range(len(a.targets)))
    axes[0].set_yticklabels(a.targets)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{a.out}/posisi_validitas_rasio.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------------- gambar 2: sebar lab vs ONLIMO dan model ----------------
    n = len(a.targets)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(12, 6))
    for ax, t in zip(axes.ravel(), a.targets):
        L = lab
        for col, nm in [(t + "_onl", "ONLIMO vs lab"), (t + "_model", "Model vs lab")]:
            m = L[[t, col]].dropna()
            m = m[(m[t] > 0) & (m[col] > 0)]
            ax.scatter(m[t], m[col], s=14, alpha=0.75, color=WARNA[nm], label=nm.split(" vs")[0], edgecolor="none")
        v = pd.concat([L[t], L[t + "_onl"], L[t + "_model"]]).dropna()
        v = v[v > 0]
        if len(v):
            lo, hi = v.min() / 1.5, v.max() * 1.5
            ax.plot([lo, hi], [lo, hi], color="0.4", lw=0.8, ls="--")
            if t != "pH":
                ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel(f"Lab {SATUAN[t]}".strip(), fontsize=8)
    axes.ravel()[0].legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel("ONLIMO / model")
    axes[1, 0].set_ylabel("ONLIMO / model")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{a.out}/sebar_lab_vs_onlimo_model.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------------- gambar 3: kurva belajar ----------------
    if lc_rows:
        LC = pd.DataFrame(lc_rows)
        fig, ax = plt.subplots(figsize=(6.2, 4))
        for t, x in LC.groupby("param", sort=False):
            ax.errorbar(x.porsi_latih * 100, x.R2_rerata, yerr=x.R2_sd, marker="o", ms=3.5, lw=1.2, capsize=2, label=t)
        ax.set_xlabel("Porsi data latih yang dipakai (%)")
        ax.set_ylabel("R² validasi silang 5-lipat")
        ax.axhline(0, color="0.5", lw=0.6)
        ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper left")
        ax.grid(color="0.92", lw=0.6)
        fig.tight_layout()
        fig.savefig(f"{a.out}/kurva_belajar.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    print("Selesai ->", a.out)


if __name__ == "__main__":
    main()
