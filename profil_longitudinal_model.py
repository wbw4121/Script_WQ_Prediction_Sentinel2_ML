#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PROFIL HULU–HILIR HASIL MODEL DI TITIK INTERPOLASI 1 KM (PROTOKOL ACAK DAN GRUP)
================================================================================
Untuk tiap parameter dan tiap protokol (hiperparameter hasil tuning tahap 5 acak / grup):
  - RF dilatih pada seluruh data latih dengan fitur M2 (lokasi + waktu + meteorologi + citra) dan
    M0 (lokasi + waktu saja, tanpa citra) sebagai pembanding.
  - Model diterapkan pada fitur citra per scene di 1.733 titik jaringan (periode data latih saja),
    lalu diringkas per titik: median semua scene, median musim hujan (Okt–Mar) dan kemarau (Jun–Sep).
  - Area of applicability (AOA; Meyer & Pebesma 2021): porsi scene per titik yang fiturnya masih
    mirip data latih (bobot = kepentingan fitur RF; ambang dari validasi silang per stasiun).

Diagnostik yang dihasilkan:
  - korelasi profil M2 vs M0 sepanjang alur  -> seberapa besar pola hulu–hilir hanya berasal dari lokasi;
  - kecocokan prediksi di titik stasiun dengan median ONLIMO (Spearman antarstasiun);
  - median per zona (hilir/delta, tengah, hulu) dan rasio kemarau/hujan sepanjang alur.

Butuh tahap5_pemodelan.py dan analisis_dinamika.py di folder yang sama.

Contoh:
  python profil_longitudinal_model.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json \
     --kombinasi-acak hasil_tahap5acak_normal/semua_kombinasi.csv --kombinasi-grup hasil_tahap5grup_normal/semua_kombinasi.csv \
     --scene hasil_tahap3/prediksi_A_perscene_fitur.csv.gz --points kapuas_points_gee.csv \
     --onlimo hasil_qc/onlimo_bersih.csv --out hasil_profil_model
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tahap5_pemodelan as t5
from analisis_dinamika import jarak_muara, hav, ZONA, LOG, SAT

warnings.filterwarnings("ignore")
TARGETS = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
QMAP = {"25%": 0.75, "50%": 0.50, "75%": 0.25, None: None, "semua": None}
BAWAAN = {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": 0.5}
WP = {"acak": "#0B4A9E", "grup": "#C2410C"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.unicode_minus": False})


class AOA:
    """Dissimilarity index (Meyer & Pebesma 2021), versi ringkas – sama dengan tahap 6."""

    def __init__(self, Xtr, groups, weights):
        self.cols = list(Xtr.columns)
        self.mu, self.sd = Xtr.mean(), Xtr.std().replace(0, 1)
        self.w = np.asarray([weights.get(c, 0.0) for c in self.cols]) + 1e-9
        Z = self._z(Xtr)
        d = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        self.dbar = np.nanmean(d[np.triu_indices(len(Z), 1)])
        di = np.zeros(len(Z))
        g = np.asarray(groups)
        for k in np.unique(g):
            m = g == k
            di[m] = NearestNeighbors(n_neighbors=1).fit(Z[~m]).kneighbors(Z[m])[0][:, 0] / self.dbar
        q1, q3 = np.percentile(di, [25, 75])
        self.thr = di[di <= q3 + 1.5 * (q3 - q1)].max()
        self.nn = NearestNeighbors(n_neighbors=1).fit(Z)

    def _z(self, X):
        return ((X[self.cols] - self.mu) / self.sd).fillna(0).values * self.w

    def di(self, X):
        return self.nn.kneighbors(self._z(X))[0][:, 0] / self.dbar


def params_dari(K, t):
    r = K[(K.target == t) & (K.algoritme == "RF") & (K.konfigurasi == "M2")].sort_values("r2", ascending=False)
    return (json.loads(r.params.iloc[0]), r.subset.iloc[0]) if len(r) else (dict(BAWAAN), "50%")


def rolling_med(x, y, w=15):
    o = np.argsort(x)
    return np.asarray(x)[o], pd.Series(np.asarray(y)[o]).rolling(w, center=True, min_periods=3).median().values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--kombinasi-acak", required=True)
    ap.add_argument("--kombinasi-grup", required=True)
    ap.add_argument("--scene", required=True, help="prediksi_A_perscene_fitur.csv.gz")
    ap.add_argument("--points", required=True, help="kapuas_points_gee.csv")
    ap.add_argument("--onlimo", required=True)
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--mulai", default=None, help="awal periode prediksi (bawaan = awal data latih)")
    ap.add_argument("--akhir", default=None, help="akhir periode prediksi (bawaan = akhir data latih)")
    ap.add_argument("--out", default="hasil_profil_model")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.data, parse_dates=["date"])
    G = json.load(open(a.groups))
    spek = [c for c in G["spektral_kanal"] + G["spektral_turunan"] if c in df]
    lokasi = G["spasial"] + [c for c in ["width_est_m", "chain_km"] if c in df]
    meteo = [c for c in G["meteorologi"] if c in df]
    CFG = {"M0": lokasi + G["temporal"], "M2": lokasi + G["temporal"] + meteo + spek}
    K = {"acak": pd.read_csv(a.kombinasi_acak), "grup": pd.read_csv(a.kombinasi_grup)}
    mulai = pd.Timestamp(a.mulai) if a.mulai else df.date.min()
    akhir = pd.Timestamp(a.akhir) if a.akhir else df.date.max()

    # ---------------- titik jaringan & jarak dari muara ----------------
    g = pd.read_csv(a.points, sep=None, engine="python")
    g["jarak_muara_km"], km_sintang = jarak_muara(g.segment, g.chain_km, g)
    s3 = g[g.segment == 3].iloc[0]
    x1 = g[g.segment == 1]
    c1_cabang = x1.chain_km.values[np.argmin(np.hypot(x1.longitude - s3.longitude, x1.latitude - s3.latitude))]
    utama = ((g.segment == 1) & (g.chain_km >= c1_cabang)) | ((g.segment == 3) & (g.chain_km <= 391)) | (g.segment == 7)
    g["alur"] = np.where(utama, "Kapuas utama", np.where(g.segment == 1, "Kapuas Besar (cabang delta)",
                         g.segment.map({2: "Landak", 3: "Melawi", 4: "Sekadau", 5: "Sekadau", 6: "Sekadau", 8: "Melawi"})))
    g["zona"] = np.where(g.jarak_muara_km < 60, ZONA[0], np.where(g.jarak_muara_km <= km_sintang, ZONA[1], ZONA[2]))

    # stasiun ONLIMO -> titik terdekat
    on = pd.read_csv(a.onlimo, parse_dates=["date"])
    st = on.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"))
    D = hav(st.lat.values[:, None], st.lon.values[:, None], g.latitude.values[None], g.longitude.values[None])
    st["point_id"] = g.point_id.values[D.argmin(1)]
    st = st.join(g.set_index("point_id")[["jarak_muara_km", "alur"]], on="point_id")

    # ---------------- fitur scene ----------------
    need = set(CFG["M2"]) | {"point_id", "date"}
    sc = pd.read_csv(a.scene, usecols=lambda c: c in need or c in ("month_sin", "month_cos"), parse_dates=["date"])
    sc = sc[(sc.date >= mulai) & (sc.date <= akhir)].reset_index(drop=True)
    if "month_sin" not in sc:
        mm = sc.date.dt.month
        sc["month_sin"], sc["month_cos"] = np.sin(2 * np.pi * mm / 12), np.cos(2 * np.pi * mm / 12)
    m = sc.date.dt.month
    sc["musim"] = np.where(m.isin([6, 7, 8, 9]), "kemarau", np.where(m.isin([4, 5]), "transisi", "hujan"))
    print(f"Scene dalam periode {mulai.date()} – {akhir.date()}: {len(sc):,} baris, {sc.point_id.nunique()} titik", flush=True)

    hasil = {p: g[["point_id", "segment", "chain_km", "jarak_muara_km", "alur", "zona"]].set_index("point_id").copy()
             for p in ["acak", "grup"]}
    ring = []
    for t in a.targets:
        d = df[df[t].notna()].reset_index(drop=True)
        y = d[t].values.astype(float)
        for prot in ["acak", "grup"]:
            params, sub = params_dari(K[prot], t)
            H = hasil[prot]
            for cfg in ["M2", "M0"]:
                q = QMAP.get(sub) if cfg == "M2" else None
                pipe = t5.fixed_pipe("RF", q, params, len(CFG[cfg])).fit(d[CFG[cfg]], y)
                pr = pd.Series(np.ravel(pipe.predict(sc[CFG[cfg]])), index=sc.index)
                tmp = sc[["point_id", "musim"]].assign(v=pr)
                H[f"{t}_{cfg}"] = tmp.groupby("point_id").v.median()
                if cfg == "M2":
                    for ms in ["hujan", "kemarau"]:
                        H[f"{t}_{cfg}_{ms}"] = tmp[tmp.musim == ms].groupby("point_id").v.median()
                    sel = list(np.array(CFG["M2"])[pipe.named_steps["sel"].keep_])
                    imp = dict(zip(sel, pipe.named_steps["m"].feature_importances_))
                    aoa = AOA(d[sel], d.station.astype(str).values, imp)
                    inA = pd.Series(aoa.di(sc[sel]) <= aoa.thr, index=sc.index)
                    H[f"{t}_AOA"] = inA.groupby(sc.point_id).mean()
            H["n_scene"] = sc.groupby("point_id").size()

            U = H[H.alur == "Kapuas utama"].dropna(subset=[f"{t}_M2"])
            stv = st.join(on.groupby("station")[t].median().rename("onlimo"))
            stv["pred"] = H.loc[stv.point_id, f"{t}_M2"].values
            zm = U.groupby("zona")[f"{t}_M2"].median()
            zo = stv[stv.alur == "Kapuas utama"].groupby(pd.cut(stv.jarak_muara_km, [-1, 60, km_sintang, 1e4], labels=ZONA)).onlimo.median()
            ratio = (U[f"{t}_M2_kemarau"] / U[f"{t}_M2_hujan"]).groupby(U.zona).median()
            ring.append({
                "param": t, "protokol": prot, "n_titik_utama": len(U),
                "rho_profil_vs_jarak": stats.spearmanr(U.jarak_muara_km, U[f"{t}_M2"])[0],
                "R2_profil_M2_dari_M0": np.corrcoef(U[f"{t}_M2"], U[f"{t}_M0"])[0, 1] ** 2,
                "porsi_titik_dalam_AOA_%": 100 * (H[f"{t}_AOA"] >= 0.5).mean(),
                "porsi_titik_utama_dalam_AOA_%": 100 * (U[f"{t}_AOA"] >= 0.5).mean(),
                "rho_pred_vs_onlimo_di_stasiun": stats.spearmanr(stv.pred, stv.onlimo, nan_policy="omit")[0],
                **{f"pred_{z.split(' ')[0]}": zm.get(z, np.nan) for z in ZONA},
                **{f"onlimo_{z.split(' ')[0]}": zo.get(z, np.nan) for z in ZONA},
                **{f"rasio_kemarau_hujan_{z.split(' ')[0]}": ratio.get(z, np.nan) for z in ZONA}})
            print(f"{t} [{prot}] M2~M0 R2={ring[-1]['R2_profil_M2_dari_M0']:.2f} | AOA utama "
                  f"{ring[-1]['porsi_titik_utama_dalam_AOA_%']:.0f}% | rho stasiun {ring[-1]['rho_pred_vs_onlimo_di_stasiun']:.2f}", flush=True)

    R = pd.DataFrame(ring)
    R.round(3).to_csv(f"{a.out}/ringkasan_profil_model.csv", index=False)
    for prot, H in hasil.items():
        H.round(4).to_csv(f"{a.out}/prediksi_titik_{prot}.csv")

    # ---------------- gambar 1: profil sepanjang Kapuas utama ----------------
    stmed = on.groupby("station")[a.targets].median().join(st)
    n = len(a.targets)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(14, 6.6), squeeze=False)
    for ax, t in zip(axes.ravel(), a.targets):
        for prot in ["acak", "grup"]:
            U = hasil[prot]
            U = U[(U.alur == "Kapuas utama")].dropna(subset=[f"{t}_M2"])
            ok = U[f"{t}_AOA"] >= 0.5
            ax.scatter(U.jarak_muara_km[~ok], U[f"{t}_M2"][~ok], s=2, color="0.8", zorder=1)
            xs, ys = rolling_med(U.jarak_muara_km, U[f"{t}_M2"])
            ax.plot(xs, ys, color=WP[prot], lw=1.3, label=f"M2 {prot}", zorder=3)
            if prot == "acak":
                xs, ys = rolling_med(U.jarak_muara_km, U[f"{t}_M0"])
                ax.plot(xs, ys, color="0.35", lw=1.0, ls="--", label="M0 acak (tanpa citra)", zorder=2)
        s = stmed[stmed.alur == "Kapuas utama"]
        ax.scatter(s.jarak_muara_km, s[t], s=26, color="black", marker="D", label="median ONLIMO", zorder=4)
        ax.axvline(km_sintang, color="0.75", lw=0.6, ls=":")
        if t in LOG:
            ax.set_yscale("log")
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("Jarak dari muara (km)", fontsize=8)
        ax.set_ylabel(f"{t} {SAT[t]}".strip(), fontsize=8)
        ax.grid(color="0.93", lw=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="o", ls="", ms=3, color="0.8")); l.append("titik di luar AOA")
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Profil hulu–hilir Kapuas utama dari prediksi model (median per titik; garis = median bergerak 15 km)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(f"{a.out}/profil_model_kapuas_utama.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------------- gambar 2: rasio kemarau/hujan sepanjang alur ----------------
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(14, 6), squeeze=False)
    for ax, t in zip(axes.ravel(), a.targets):
        for prot in ["acak", "grup"]:
            U = hasil[prot]
            U = U[U.alur == "Kapuas utama"].dropna(subset=[f"{t}_M2_kemarau", f"{t}_M2_hujan"])
            xs, ys = rolling_med(U.jarak_muara_km, U[f"{t}_M2_kemarau"] / U[f"{t}_M2_hujan"])
            ax.plot(xs, ys, color=WP[prot], lw=1.3, label=prot)
        ax.axhline(1, color="0.5", lw=0.7, ls="--")
        ax.axvline(km_sintang, color="0.75", lw=0.6, ls=":")
        ax.set_title(t, fontsize=9.5)
        ax.set_xlabel("Jarak dari muara (km)", fontsize=8)
        ax.set_ylabel("Rasio kemarau / hujan", fontsize=8)
        ax.grid(color="0.93", lw=0.6)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Rasio prediksi musim kemarau / hujan sepanjang Kapuas utama (M2)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{a.out}/rasio_musim_model_kapuas_utama.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    with pd.option_context("display.width", 250):
        print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
