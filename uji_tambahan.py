#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UJI TAMBAHAN TAHAP 5 (masukan pembimbing/penguji)
=================================================
Tiga analisis, dijalankan terpisah dengan sub-perintah:

  spektral     Konfigurasi tanpa fitur spasial, temporal, dan morfologi alur:
                 SPEK     = 41 fitur spektral saja (12 kanal + 29 turunan)
                 SPEK_MET = spektral + 19 fitur meteorologi ERA5-Land
               Algoritme = algoritme model terbaik tahap 5 untuk target & protokol yang sama.
               Tuning Optuna dan seleksi Spearman 25/50/75 % sama persis dengan tahap 5,
               lalu dibandingkan dengan M0/M1/M2/PAPER dari semua_kombinasi.csv.

  jendela      Pengaruh jendela pencocokan citra–ONLIMO 0/1/2 hari terhadap akurasi.
               Model terbaik tahap 5 (hiperparameter tetap) dilatih dengan pasangan |dt| <= k,
               tetapi SELALU diuji pada pasangan dt = 0 saja, sehingga data uji ketiga jendela sama.
               Uji beda terhadap jendela 1 hari (konfigurasi tesis):
                 acak -> uji-t resampling terkoreksi (Nadeau & Bengio, 2003) pada MSE per lipatan
                 LOSO -> Wilcoxon pada RMSE per stasiun

  variabilitas Perubahan nilai ONLIMO harian antarhari (tanpa model): R² maksimum yang masih
               mungkin bila label tergeser 1 atau 2 hari, perubahan relatif median, dan
               autokorelasi di dalam stasiun.

Letakkan di folder yang sama dengan tahap5_pemodelan.py.

Contoh:
  python uji_tambahan.py spektral --data hasil_tahap3/dataset_latih_w1.csv \
      --groups hasil_tahap3/grup_fitur.json --acak hasil_tahap5acak_normal \
      --grup hasil_tahap5grup_normal --out hasil_uji_tambahan [--targets DO TSS] [--trials 25]

  python uji_tambahan.py jendela --data hasil_tahap3/dataset_latih_w2.csv \
      --groups hasil_tahap3/grup_fitur.json --acak hasil_tahap5acak_normal \
      --grup hasil_tahap5grup_normal --out hasil_uji_tambahan

  python uji_tambahan.py variabilitas --onlimo hasil_qc/onlimo_bersih.csv --out hasil_uji_tambahan

Catatan: mode 'jendela' WAJIB memakai dataset_latih_w2.csv (memuat semua pasangan |dt| <= 2
beserta kolom dt_<target>).
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut

warnings.filterwarnings("ignore")
TARGETS = ["DO", "BOD", "COD", "TSS", "pH", "TDS", "Nitrat", "Amonia"]
PROTOKOL = {"acak": "acak 5-fold", "grup": "LOSO"}


# ============================== UTILITAS ====================================

def baca(path):
    return pd.read_csv(path, sep=None, engine="python")


def grup_fitur(T5, df, path):
    G = json.load(open(path))
    ex = set(T5.EXCLUDE_FEATURES)
    return {k: [c for c in v if c not in ex and c in df] for k, v in G.items()}


def konfigurasi(grp):
    base0 = grp["spasial"] + grp["temporal"] + grp.get("morfologi_alur", [])
    met = grp.get("meteorologi", [])
    spec = grp["spektral_kanal"] + grp["spektral_turunan"]
    return {"M0": base0, "M1": base0 + met, "M2": base0 + met + spec,
            "PAPER": spec + grp["spasial"] + grp["temporal"],
            "SPEK": spec, "SPEK_MET": spec + met}


def model_terbaik(run_dir, t):
    """(algoritme, konfigurasi, subset, params, semua baris algoritme tsb.) dari hasil tahap 5."""
    v = baca(os.path.join(run_dir, "validasi_model_terbaik.csv"))
    v = v[v.target == t]
    if v.empty:
        return None
    alg, cfg, sub = [s.strip() for s in str(v.model.iloc[0]).split("|")]
    k = baca(os.path.join(run_dir, "semua_kombinasi.csv"))
    k = k[(k.target == t) & (k.algoritme == alg)].copy()
    r = k[(k.konfigurasi == cfg) & (k.subset == sub)]
    params = json.loads(r.params.iloc[0]) if len(r) and isinstance(r.params.iloc[0], str) else {}
    return alg, cfg, sub, params, k


def siapkan(T5, protokol, run_dir):
    T5.PROTOCOL["mode"] = protokol
    T5.set_skala(T5.baca_skala_run(run_dir))


def lipatan(protokol, d):
    if protokol == "acak":
        return list(KFold(5, shuffle=True, random_state=42).split(d))
    return list(LeaveOneGroupOut().split(d, groups=d["station"].astype(str).values))


def baseline(d, y, sp, protokol):
    p = np.full(len(y), np.nan)
    for tr, te in sp:
        if protokol == "acak":
            m = pd.Series(y[tr]).groupby(d.station.values[tr]).mean()
            p[te] = pd.Series(d.station.values[te]).map(m).fillna(y[tr].mean()).values
        else:
            p[te] = y[tr].mean()
    return r2_score(y, p)


# ============================== MODE SPEKTRAL ===============================

def mode_spektral(a, T5):
    df = pd.read_csv(a.data, parse_dates=["date"])
    grp = grup_fitur(T5, df, a.groups)
    C = konfigurasi(grp)
    print({k: len(v) for k, v in C.items()})
    semua, ringkas = [], []
    for protokol, run_dir in (("acak", a.acak), ("grup", a.grup)):
        siapkan(T5, protokol, run_dir)
        for t in a.targets:
            bm = model_terbaik(run_dir, t)
            if bm is None:
                continue
            alg, _, _, _, ref = bm
            d = df[df[t].notna()].reset_index(drop=True)
            y = d[t].values.astype(float)
            log = T5.LOG_TARGET[t]
            yt = np.log1p(y) if log else y
            inv = np.expm1 if log else (lambda v: v)
            groups = d["station"].astype(str).values
            sp = lipatan(protokol, d)
            print(f"\n=== {PROTOKOL[protokol]} | {t} | {alg} | n={len(d)} ===", flush=True)
            baru = []
            for cfg in ("SPEK", "SPEK_MET"):
                X = d[C[cfg]]
                for qn, q in T5.QUANTILES.items():
                    t0 = time.time()
                    params, _ = T5.tune(alg, q, X, yt, groups, a.trials)
                    pred, nsel = T5.cv_predict(alg, q, params, X, yt, sp)
                    m = T5.metrics(y, inv(pred), nsel)
                    baru.append({"target": t, "konfigurasi": cfg, "subset": qn, "algoritme": alg,
                                 "n_fitur": nsel, **m, "params": json.dumps(params)})
                    print(f"  {cfg:8s} {qn:4s} R²={m['r2']:.3f} RMSE={m['rmse']:.3g} "
                          f"({time.time() - t0:.0f}s)", flush=True)
            R = pd.concat([ref[[c for c in baru[0] if c in ref]], pd.DataFrame(baru)], ignore_index=True)
            R["skor"] = T5.weighted_score(R)
            R["protokol"] = PROTOKOL[protokol]
            semua.append(R)
            row = {"protokol": PROTOKOL[protokol], "target": t, "algoritme": alg,
                   "baseline": baseline(d, y, sp, protokol)}
            for cfg in ("M0", "M1", "M2", "PAPER", "SPEK", "SPEK_MET"):
                s = R[R.konfigurasi == cfg]
                row[cfg] = s.sort_values("skor", ascending=False).r2.iloc[0] if len(s) else np.nan
            row["SPEK − baseline"] = row["SPEK"] - row["baseline"]
            row["M2 − SPEK_MET (sumbangan lokasi+waktu+morfologi)"] = row["M2"] - row["SPEK_MET"]
            row["M2 − M1 (sumbangan spektral)"] = row["M2"] - row["M1"]
            ringkas.append(row)
            pd.DataFrame(ringkas).round(3).to_csv(os.path.join(a.out, "ringkasan_spektral.csv"), index=False)
    pd.concat(semua).to_csv(os.path.join(a.out, "spektral_semua_kombinasi.csv"), index=False)
    print("\n", pd.DataFrame(ringkas).round(3).to_string(index=False))


# ============================== MODE JENDELA ================================

def nadeau_bengio(d1, d2, n_uji, n_latih):
    """Uji-t resampling terkoreksi untuk selisih skor per lipatan (dua sisi)."""
    dif = np.asarray(d1) - np.asarray(d2)
    k = len(dif)
    s2 = np.var(dif, ddof=1)
    if k < 2 or s2 == 0:
        return np.nan
    tstat = dif.mean() / np.sqrt((1 / k + n_uji / n_latih) * s2)
    return 2 * stats.t.sf(abs(tstat), k - 1)


def mode_jendela(a, T5):
    f_out = os.path.abspath(os.path.join(a.out, "ringkasan_jendela.csv"))
    print(f"Hasil akan ditulis ke: {f_out} (diperbarui setiap satu target selesai)", flush=True)
    df = pd.read_csv(a.data, parse_dates=["date"])
    grp = grup_fitur(T5, df, a.groups)
    C = konfigurasi(grp)
    rows = []
    for protokol, run_dir in (("acak", a.acak), ("grup", a.grup)):
        siapkan(T5, protokol, run_dir)
        f_val = os.path.join(run_dir, "validasi_model_terbaik.csv")
        if not os.path.exists(f_val):
            print(f"[{PROTOKOL[protokol]}] DILEWATI: {os.path.abspath(f_val)} tidak ditemukan. "
                  f"Periksa nama folder --{protokol}.")
            continue
        for t in a.targets:
            if f"dt_{t}" not in df:
                print(f"[{PROTOKOL[protokol]}] {t} DILEWATI: kolom dt_{t} tidak ada di {a.data} "
                      "(gunakan dataset_latih_w2.csv keluaran tahap 3).")
                continue
            bm = model_terbaik(run_dir, t)
            if bm is None:
                print(f"[{PROTOKOL[protokol]}] {t} DILEWATI: tidak ada di validasi_model_terbaik.csv")
                continue
            alg, cfg, sub, params, _ = bm
            q = T5.QUANTILES.get(sub)
            d = df[df[t].notna()].reset_index(drop=True)
            dt = d[f"dt_{t}"].abs().values
            y = d[t].values.astype(float)
            log = T5.LOG_TARGET[t]
            yt = np.log1p(y) if log else y
            inv = np.expm1 if log else (lambda v: v)
            X = d[C[cfg]]
            sp = lipatan(protokol, d)
            uji0 = dt == 0
            print(f"\n=== {PROTOKOL[protokol]} | {t} | {alg} {cfg} {sub} | pasangan dt=0: {uji0.sum()} ===",
                  flush=True)
            hasil = {}
            for k in (0, 1, 2):
                pred = np.full(len(y), np.nan)
                mse_lip, rmse_st, n_latih = [], {}, []
                for tr, te in sp:
                    trk, te0 = tr[dt[tr] <= k], te[dt[te] == 0]
                    if len(te0) == 0 or len(trk) < 10:
                        continue
                    pipe = T5.fixed_pipe(alg, q, params, X.shape[1]).fit(X.iloc[trk], yt[trk])
                    pred[te0] = inv(np.ravel(pipe.predict(X.iloc[te0])))
                    e = pred[te0] - y[te0]
                    mse_lip.append(np.mean(e ** 2))
                    n_latih.append(len(trk))
                    if protokol == "grup":
                        rmse_st[d.station.values[te0][0]] = np.sqrt(np.mean(e ** 2))
                ok = uji0 & ~np.isnan(pred)
                hasil[k] = {"r2": r2_score(y[ok], pred[ok]), "rmse": np.sqrt(np.mean((pred[ok] - y[ok]) ** 2)),
                            "mse_lip": mse_lip, "rmse_st": pd.Series(rmse_st),
                            "n_latih": int(np.mean(n_latih)), "n_uji": int(ok.sum())}
                print(f"  jendela ±{k} hari: n latih/lipatan={hasil[k]['n_latih']}, "
                      f"R² (uji dt=0)={hasil[k]['r2']:.3f}, RMSE={hasil[k]['rmse']:.3g}", flush=True)
            for k in (0, 1, 2):
                p = np.nan
                if k != 1:
                    if protokol == "acak":
                        n_uji = hasil[1]["n_uji"] / len(hasil[1]["mse_lip"])
                        p = nadeau_bengio(hasil[k]["mse_lip"], hasil[1]["mse_lip"], n_uji, hasil[1]["n_latih"])
                    else:
                        s1, s2 = hasil[k]["rmse_st"].align(hasil[1]["rmse_st"], join="inner")
                        if len(s1) >= 5 and not np.allclose(s1, s2):
                            p = stats.wilcoxon(s1, s2).pvalue
                rows.append({"protokol": PROTOKOL[protokol], "target": t, "model": f"{alg} | {cfg} | {sub}",
                             "jendela_hari": k, "n_latih_per_lipatan": hasil[k]["n_latih"],
                             "n_uji_dt0": hasil[k]["n_uji"], "r2_uji_dt0": hasil[k]["r2"],
                             "rmse_uji_dt0": hasil[k]["rmse"],
                             "selisih_r2_vs_1hari": hasil[k]["r2"] - hasil[1]["r2"],
                             "p_beda_vs_1hari": p})
            pd.DataFrame(rows).round(4).to_csv(f_out, index=False)
            print(f"  -> tersimpan: {f_out}", flush=True)
    if not rows:
        print("\nTIDAK ADA HASIL: semua target dilewati (lihat pesan DILEWATI di atas). Tidak ada berkas yang ditulis.")
        return
    print("\n", pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nBerkas hasil: {f_out}")


# ============================ MODE VARIABILITAS =============================

ALIAS_KOLOM = {"date": ["date", "tanggal", "tgl", "datetime", "waktu", "time"],
               "station": ["station", "stasiun", "kode_stasiun", "id_stasiun", "site"]}


def baca_onlimo(path):
    """Baca onlimo_bersih.csv dengan toleran: pemisah ',' atau ';' (CSV yang
    pernah disimpan ulang dari Excel berbahasa Indonesia), BOM, spasi, dan
    nama kolom 'Tanggal'/'STASIUN' versi lama."""
    d = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    d.columns = [str(c).strip() for c in d.columns]
    if "Unnamed: 0" in d.columns:
        d = d.drop(columns="Unnamed: 0")
    lower = {c.lower(): c for c in d.columns}
    for baku, alias in ALIAS_KOLOM.items():
        if baku in d.columns:
            continue
        hit = next((lower[x] for x in alias if x in lower), None)
        if hit is None:
            raise SystemExit(f"Kolom '{baku}' tidak ditemukan di {path}.\n"
                             f"Kolom yang ada: {list(d.columns)}\n"
                             "Pastikan berkas ini keluaran qc_onlimo_kapuas.py dan tidak disimpan ulang dari Excel.")
        d = d.rename(columns={hit: baku})
    d["date"] = pd.to_datetime(d["date"], errors="coerce", dayfirst=not str(d["date"].iloc[0])[:4].isdigit())
    d = d.dropna(subset=["date"])
    d["date"] = d["date"].dt.normalize()
    for p in TARGETS:
        if p in d and not pd.api.types.is_numeric_dtype(d[p]):   # desimal koma dari Excel
            d[p] = pd.to_numeric(d[p].astype(str).str.replace(",", "."), errors="coerce")
    return d.sort_values(["station", "date"])


def mode_variabilitas(a):
    if not a.onlimo:
        raise SystemExit("Mode variabilitas memerlukan --onlimo hasil_qc/onlimo_bersih.csv")
    d = baca_onlimo(a.onlimo)
    print(f"Membaca {a.onlimo}: {len(d)} baris, {d['station'].nunique()} stasiun, "
          f"{d['date'].min():%Y-%m-%d} s.d. {d['date'].max():%Y-%m-%d}")
    rows = []
    for p in [t for t in a.targets if t in d]:
        x = d[["station", "date", p]].dropna()
        V = x[p].var()
        r = {"parameter": p, "n_hari_stasiun": len(x)}
        for k in (1, 2):
            sh = x.copy()
            sh["date"] = sh["date"] - pd.Timedelta(days=k)
            m = x.merge(sh, on=["station", "date"], suffixes=("", "_k"))
            dif = m[p + "_k"] - m[p]
            aa = m[p] - m.groupby("station")[p].transform("mean")
            bb = m[p + "_k"] - m.groupby("station")[p + "_k"].transform("mean")
            r[f"R2_maks_bila_geser_{k}hari"] = 1 - np.mean(dif ** 2) / V
            r[f"perubahan_relatif_median_{k}hari_%"] = 100 * np.median(np.abs(dif) / m[p].abs().replace(0, np.nan))
            r[f"autokorelasi_dalam_stasiun_{k}hari"] = np.corrcoef(aa, bb)[0, 1]
        rows.append(r)
    o = pd.DataFrame(rows).round(3)
    o.to_csv(os.path.join(a.out, "variabilitas_antarhari_onlimo.csv"), index=False)
    print(o.to_string(index=False))


# ================================== MAIN ====================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["spektral", "jendela", "variabilitas"])
    ap.add_argument("--data")
    ap.add_argument("--groups")
    ap.add_argument("--acak", help="folder hasil tahap 5 protokol acak")
    ap.add_argument("--grup", help="folder hasil tahap 5 protokol LOSO (grup)")
    ap.add_argument("--onlimo", help="hasil_qc/onlimo_bersih.csv (mode variabilitas)")
    ap.add_argument("--out", default="hasil_uji_tambahan")
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--trials", type=int, default=25)
    a = ap.parse_args()
    print(f"uji_tambahan.py (versi 15-12-2026) | mode {a.mode} | Python: {sys.executable}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "variabilitas":
        return mode_variabilitas(a)
    import tahap5_pemodelan as T5
    (mode_spektral if a.mode == "spektral" else mode_jendela)(a, T5)


if __name__ == "__main__":
    main()
