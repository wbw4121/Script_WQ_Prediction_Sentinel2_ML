#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAHAP 6 – PREDIKSI SPASIOTEMPORAL, KEBERLAKUAN MODEL & ANALISIS VARIABILITAS
===========================================================================
Masukan:
  --run       folder tahap 5 (model/model_<target>.joblib, opsional nested_dan_baseline.csv)
  --t3        folder tahap 3 (dataset_latih_w*.csv, prediksi_A_perscene_fitur.csv.gz,
              prediksi_B_komposit_fitur.csv.gz)
  --train     dataset latih yang dipakai di tahap 5 (untuk area of applicability)
  --onlimo    onlimo_bersih.csv (variabilitas observasi in situ)
Langkah:
  6.1  Prediksi Opsi A (per citra) -> agregasi median per titik × musim
       Prediksi Opsi B (komposit musiman) bila fitur model tersedia di data komposit
  6.2  Area of applicability (AOA; Meyer & Pebesma 2021): indeks ketidakmiripan (DI)
       titik prediksi terhadap data latih pada ruang fitur terstandar dan berbobot
       kepentingan fitur; ambang dari DI validasi-silang per grup. Titik di luar AOA
       ditandai (prediksi = ekstrapolasi).
  6.3  Kelas mutu air PP 22/2021 (Lampiran VI) per titik × musim  [VERIFIKASI ambang!]
  6.4  Variabilitas (Tujuan 2):
         a. OBSERVASI ONLIMO: median per stasiun × musim, Kruskal–Wallis musim,
            antar-kelas lebar
         b. PREDIKSI: profil memanjang per segmen & musim, Kruskal–Wallis musim,
            perbedaan antar-kelas lebar, peta titik, % titik melampaui kelas II
Keluaran: prediksi_titik_musim_<A|B>.csv (siap dibuka di QGIS: lon/lat), statistik & gambar.

Letakkan satu folder dengan tahap5_pemodelan.py.
Penggunaan:
  python tahap6_prediksi_variabilitas.py --run hasil_tahap5 --t3 hasil_tahap3 \
      --train hasil_tahap3/dataset_latih_w1.csv --onlimo hasil_qc/onlimo_bersih.csv \
      --points kapuas_points_gee.csv --out hasil_tahap6
"""
import argparse
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tahap5_pemodelan as T5  # noqa: E402
import __main__  # noqa: E402
__main__.SpearmanSelector, __main__.ClipPLS = T5.SpearmanSelector, T5.ClipPLS
warnings.filterwarnings("ignore")

TARGETS = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
UNIT = {"TSS": "mg/L", "COD": "mg/L", "BOD": "mg/L", "DO": "mg/L", "pH": "", "TDS": "mg/L",
        "Nitrat": "mg/L", "Amonia": "mg/L"}
VALID = {"TSS": (0, 5000), "COD": (0, 1500), "BOD": (0, 500), "DO": (0, 15), "pH": (3, 10),
         "TDS": (0, 2000), "Nitrat": (0, 200), "Amonia": (0, 200)}
# PP 22/2021 Lampiran VI, sungai: batas kelas I, II, III, IV  -> VERIFIKASI dengan dokumen resmi
#   'max': nilai <= batas;  'min': nilai >= batas (DO);  'range': dalam rentang (pH)
PP22 = {"TSS": ("max", [40, 50, 100, 400]), "COD": ("max", [10, 25, 40, 80]),
        "BOD": ("max", [2, 3, 6, 12]), "DO": ("min", [6, 4, 3, 1]),
        "TDS": ("max", [1000, 1000, 1000, 2000]), "Nitrat": ("max", [10, 10, 20, 20]),
        "Amonia": ("max", [0.1, 0.2, 0.5, np.inf]), "pH": ("range", [(6, 9)] * 4)}
SEASON_ORDER = ["HUJAN", "TRANSISI", "KEMARAU"]


def pp22_class(v, t):
    """1–4 = kelas I–IV terpenuhi; 5 = melampaui kelas IV."""
    kind, lim = PP22[t]
    v = np.asarray(v, float)
    c = np.full(v.shape, 5.0)
    for k in range(3, -1, -1):
        if kind == "max":
            ok = v <= lim[k]
        elif kind == "min":
            ok = v >= lim[k]
        else:
            ok = (v >= lim[k][0]) & (v <= lim[k][1])
        c[ok] = k + 1
    c[~np.isfinite(v)] = np.nan
    return c

# ============================ AREA OF APPLICABILITY ==========================


class AOA:
    """Dissimilarity index (Meyer & Pebesma 2021), versi ringkas."""

    def __init__(self, Xtr, groups, weights):
        self.cols = list(Xtr.columns)
        self.mu, self.sd = Xtr.mean(), Xtr.std().replace(0, 1)
        self.w = np.asarray([weights.get(c, 0.0) for c in self.cols]) + 1e-9
        Z = self._z(Xtr)
        self.Z = Z
        d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)) if len(Z) <= 3000 else None
        self.dbar = np.nanmean(d[np.triu_indices(len(Z), 1)]) if d is not None else \
            np.mean(NearestNeighbors(n_neighbors=10).fit(Z).kneighbors(Z)[0][:, 1:])
        # DI validasi-silang: jarak ke data latih dari GRUP LAIN
        di = np.zeros(len(Z))
        g = np.asarray(groups)
        for k in np.unique(g):
            m = g == k
            nn = NearestNeighbors(n_neighbors=1).fit(Z[~m])
            di[m] = nn.kneighbors(Z[m])[0][:, 0] / self.dbar
        q1, q3 = np.percentile(di, [25, 75])
        self.thr = di[di <= q3 + 1.5 * (q3 - q1)].max()
        self.nn = NearestNeighbors(n_neighbors=1).fit(Z)

    def _z(self, X):
        Z = ((X[self.cols] - self.mu) / self.sd).fillna(0).values
        return Z * self.w

    def di(self, X):
        return self.nn.kneighbors(self._z(X))[0][:, 0] / self.dbar

# ================================= MAIN =====================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--t3", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--onlimo", default=None)
    ap.add_argument("--points", default=None, help="kapuas_points_gee.csv (lon/lat titik)")
    ap.add_argument("--group", default="station")
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--out", default="hasil_tahap6")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "gambar"), exist_ok=True)

    tr = pd.read_csv(a.train, parse_dates=["date"])
    imp_path = os.path.join(a.run, "kontribusi_fitur.csv")
    IMP = pd.read_csv(imp_path) if os.path.exists(imp_path) else None
    NB = None
    nb_path = os.path.join(a.run, "nested_dan_baseline.csv")
    if os.path.exists(nb_path):
        NB = pd.read_csv(nb_path).set_index("target")

    sets = {}
    pa = os.path.join(a.t3, "prediksi_A_perscene_fitur.csv.gz")
    pb = os.path.join(a.t3, "prediksi_B_komposit_fitur.csv.gz")
    if os.path.exists(pa):
        sets["A"] = pd.read_csv(pa, parse_dates=["date"])
    if os.path.exists(pb):
        sets["B"] = pd.read_csv(pb)
    if not sets:
        raise SystemExit("Berkas prediksi tahap 3 tidak ditemukan")
    pts = None
    if a.points:
        pts = pd.read_csv(a.points, sep=None, engine="python").rename(
            columns={"longitude": "lon_p", "latitude": "lat_p"}).set_index("point_id")

    summary = []
    for opt, P in sets.items():
        P = P.copy()
        P["musim"] = P["season"].str.split("_").str[0]
        res = P[["point_id", "season", "musim", "kelas_lebar"] + (["date"] if "date" in P else [])].copy()
        for t in a.targets:
            mp = os.path.join(a.run, "model", f"model_{t}.joblib")
            if not os.path.exists(mp):
                continue
            bnd = joblib.load(mp)
            feats = bnd["fitur_masukan"]
            miss = [f for f in feats if f not in P]
            if miss:
                print(f"[{opt}] {t}: dilewati – fitur tidak ada di data prediksi ({miss[:4]}...)")
                continue
            yhat = np.ravel(bnd["pipeline"].predict(P[feats]))
            yhat = np.expm1(yhat) if bnd["log_target"] else yhat
            res[t] = np.clip(yhat, *VALID[t])
            # AOA dengan bobot kontribusi fitur model ini
            w = {}
            if IMP is not None:
                w = IMP[IMP.target == t].set_index("fitur")["kontribusi_%"].to_dict()
            if not w:
                w = {f: 1.0 for f in feats}
            sel = [f for f in feats if f in tr]
            dtr = tr[tr[t].notna()]
            aoa = AOA(dtr[sel], dtr[a.group].astype(str).values, w)
            res[f"DI_{t}"] = aoa.di(P[sel])
            res[f"AOA_{t}"] = res[f"DI_{t}"] <= aoa.thr
            print(f"[{opt}] {t}: {len(res)} prediksi | dalam AOA {100 * res[f'AOA_{t}'].mean():.0f}% "
                  f"(ambang DI {aoa.thr:.2f}) | model {bnd['algoritme']}/{bnd['konfigurasi']}", flush=True)
        done = [t for t in a.targets if t in res]
        if not done:
            continue

        # agregasi per titik × musim
        agg = {t: "median" for t in done}
        agg.update({f"AOA_{t}": "mean" for t in done})
        if "date" in res:
            agg["date"] = "count"
        G = res.groupby(["point_id", "season", "musim"]).agg(agg).reset_index()
        if "date" in G:
            G = G.rename(columns={"date": "n_citra"})
        for t in done:
            G = G.rename(columns={f"AOA_{t}": f"porsi_AOA_{t}"})
            G[f"kelas_PP22_{t}"] = pp22_class(G[t], t)
        G = G.merge(P.groupby("point_id")[["lat", "lon", "kelas_lebar"] +
                                          [c for c in ["chain_km", "segment"] if c in P]].first(),
                    on="point_id", how="left")
        if pts is not None:
            for c in ["segment", "chain_km"]:
                if c in pts and c not in G:
                    G[c] = G.point_id.map(pts[c])
        G.to_csv(os.path.join(a.out, f"prediksi_titik_musim_{opt}.csv"), index=False)

        # ---------- 6.4b variabilitas prediksi ----------
        for t in done:
            g = G[G[f"porsi_AOA_{t}"] >= 0.5]                    # hanya titik dalam AOA
            mus = [g.loc[g.musim == m, t].dropna() for m in SEASON_ORDER if (g.musim == m).any()]
            kw = stats.kruskal(*mus).pvalue if len(mus) >= 2 else np.nan
            lb = [g.loc[g.kelas_lebar == k, t].dropna() for k in g.kelas_lebar.dropna().unique()]
            kw_l = stats.kruskal(*lb).pvalue if len(lb) >= 2 and all(len(x) > 2 for x in lb) else np.nan
            row = {"opsi": opt, "target": t, "n_titik_musim": len(G),
                   "porsi_dalam_AOA_%": 100 * (G[f"porsi_AOA_{t}"] >= 0.5).mean(),
                   "median": g[t].median(), "p10": g[t].quantile(.1), "p90": g[t].quantile(.9),
                   "KW_p_musim": kw, "KW_p_kelas_lebar": kw_l,
                   "%_melampaui_kelasII": 100 * (g[f"kelas_PP22_{t}"] > 2).mean()}
            for m in SEASON_ORDER:
                row[f"median_{m}"] = g.loc[g.musim == m, t].median()
            if NB is not None and t in NB.index:
                row["R2_nested_model_log"] = NB.loc[t, "nested_r2_log"]
            summary.append(row)

            # profil memanjang per segmen & musim
            if "chain_km" in G and "segment" in G:
                segs = g.segment.value_counts().index[:4]
                fig, axes = plt.subplots(len(segs), 1, figsize=(11, 2.6 * len(segs)), squeeze=False)
                for ax, sg in zip(axes[:, 0], segs):
                    for m in SEASON_ORDER:
                        s = g[(g.segment == sg) & (g.musim == m)].groupby("chain_km")[t].median()
                        if len(s):
                            ax.plot(s.index, s.rolling(5, center=True, min_periods=1).median(), lw=1, label=m)
                    ax.set_ylabel(f"{t} {UNIT[t]}"); ax.set_title(f"segmen {sg}", fontsize=8)
                axes[0, 0].legend(fontsize=7); axes[-1, 0].set_xlabel("jarak sepanjang alur (km)")
                fig.suptitle(f"Profil memanjang {t} (Opsi {opt}, titik dalam AOA)")
                fig.savefig(os.path.join(a.out, "gambar", f"profil_{opt}_{t}.png"), dpi=120, bbox_inches="tight")
                plt.close(fig)

            # peta per musim (median antar-tahun)
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
            vmin, vmax = np.nanpercentile(G[t], [5, 95])
            for ax, m in zip(axes, SEASON_ORDER):
                s = G[G.musim == m].groupby("point_id").agg(lon=("lon", "first"), lat=("lat", "first"),
                                                             v=(t, "median"), aoa=(f"porsi_AOA_{t}", "mean"))
                ins = s.aoa >= .5
                ax.scatter(s.lon[~ins], s.lat[~ins], s=3, c="lightgrey")
                sc = ax.scatter(s.lon[ins], s.lat[ins], s=4, c=s.v[ins], cmap="viridis", vmin=vmin, vmax=vmax)
                ax.set_title(f"{m}", fontsize=9)
            fig.colorbar(sc, ax=axes, label=f"{t} {UNIT[t]}")
            fig.suptitle(f"{t} – median per musim (Opsi {opt}); abu-abu = di luar AOA")
            fig.savefig(os.path.join(a.out, "gambar", f"peta_{opt}_{t}.png"), dpi=120, bbox_inches="tight")
            plt.close(fig)

    S = pd.DataFrame(summary)
    S.round(4).to_csv(os.path.join(a.out, "ringkasan_variabilitas_prediksi.csv"), index=False)

    # ---------- 6.4a variabilitas observasi ONLIMO ----------
    if a.onlimo:
        o = pd.read_csv(a.onlimo, parse_dates=["date"])
        o["musim"] = np.where(o.date.dt.month.isin([6, 7, 8, 9]), "KEMARAU",
                              np.where(o.date.dt.month.isin([4, 5]), "TRANSISI", "HUJAN"))
        if "width_m" in o:
            o["kelas_lebar"] = pd.cut(o.width_m, [0, 100, 300, np.inf],
                                      labels=["sempit (<100 m)", "sedang (100-300 m)", "lebar (>300 m)"], right=False)
        rows = []
        order = o.groupby("station").lon.first().sort_values().index
        for t in [x for x in a.targets if x in o]:
            piv = o.pivot_table(index="station", columns="musim", values=t, aggfunc="median") \
                   .reindex(index=order, columns=SEASON_ORDER)
            piv.round(3).to_csv(os.path.join(a.out, f"onlimo_median_stasiun_musim_{t}.csv"))
            kw_m = stats.kruskal(*[o.loc[o.musim == m, t].dropna() for m in SEASON_ORDER]).pvalue
            kw_s = stats.kruskal(*[g[t].dropna() for _, g in o.groupby("station") if g[t].notna().sum() > 5]).pvalue
            kw_l = stats.kruskal(*[g[t].dropna() for _, g in o.groupby("kelas_lebar")]).pvalue \
                if "kelas_lebar" in o else np.nan
            # per stasiun: apakah musim berpengaruh?
            sig = 0
            for _, g in o.groupby("station"):
                grp = [g.loc[g.musim == m, t].dropna() for m in SEASON_ORDER]
                grp = [x for x in grp if len(x) > 5]
                if len(grp) >= 2 and stats.kruskal(*grp).pvalue < 0.05:
                    sig += 1
            rows.append({"target": t, "KW_p_musim": kw_m, "KW_p_stasiun": kw_s, "KW_p_kelas_lebar": kw_l,
                         "n_stasiun_musim_signifikan": sig, "n_stasiun": o.station.nunique(),
                         **{f"median_{m}": o.loc[o.musim == m, t].median() for m in SEASON_ORDER}})
        V = pd.DataFrame(rows)
        V.to_csv(os.path.join(a.out, "variabilitas_observasi_onlimo.csv"), index=False)
        # heatmap stasiun × musim (dinormalisasi per parameter)
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, t in zip(axes.ravel(), [x for x in a.targets if x in o]):
            piv = o.pivot_table(index="station", columns="musim", values=t, aggfunc="median") \
                   .reindex(index=order, columns=SEASON_ORDER)
            im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
            ax.set_xticks(range(3), [m[:4] for m in SEASON_ORDER])
            ax.set_yticks(range(len(order)), [s.replace("KLHK", "") for s in order], fontsize=6)
            ax.set_title(t, fontsize=9); fig.colorbar(im, ax=ax, fraction=.046)
        fig.suptitle("Median observasi ONLIMO per stasiun (barat→timur) × musim")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "gambar", "onlimo_stasiun_musim.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)
        print("\nVariabilitas observasi ONLIMO:\n", V.round(4).to_string(index=False))

    if len(S):
        print("\nRingkasan prediksi:\n", S.round(3).to_string(index=False))
    print(f"\nSelesai -> {a.out}/")


if __name__ == "__main__":
    main()
