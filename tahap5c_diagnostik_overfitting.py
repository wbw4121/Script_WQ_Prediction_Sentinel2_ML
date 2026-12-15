#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAHAP 5c – DIAGNOSTIK OVERFITTING model terbaik per target
=========================================================
Indikator yang dihitung (skala log untuk target log, skala asli untuk pH):
  1. Celah latih–validasi : R² latih (in-sample, model final pada seluruh data)
                            vs R² CV (semua_kombinasi.csv). Celah besar = model
                            menghafal data latih.
  2. Optimisme tuning     : R² CV global vs R² nested (bila nested_dan_baseline.csv
                            ada) -> bias akibat tuning yang melihat data uji.
  3. Celah spasial        : R² protokol acak vs grup (bila --run-acak diberikan)
                            -> seberapa besar model "menghafal stasiun".
  4. Kurva belajar        : R² latih & validasi pada 40/60/80/100 % data latih,
                            lipatan sama dengan protokol (grup: per stasiun/klaster).
                            Validasi naik terus = butuh data lebih banyak;
                            celah melebar/lebar konstan = overfitting.
Letakkan satu folder dengan tahap5_pemodelan.py.

Penggunaan:
  python tahap5c_diagnostik_overfitting.py --data hasil_tahap3/dataset_latih_w1.csv \
      --groups hasil_tahap3/grup_fitur.json --run hasil_tahap5 --protocol grup \
      [--run-acak hasil_tahap5_acak]
"""
import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tahap5_pemodelan as T5  # noqa: E402

FRACS = [0.4, 0.6, 0.8, 1.0]


def pick_best(R):
    best_alg = R[R.konfigurasi == "M2"].sort_values("skor", ascending=False).algoritme.iloc[0]
    c = R[R.konfigurasi.isin(["M2", "PAPER"]) & (R.algoritme == best_alg)]
    return c.sort_values("skor", ascending=False).iloc[0]


def verdict(gap, cv):
    if not np.isfinite(gap):
        return "-"
    if cv < 0.05 and gap < 0.15:
        return "underfit / tanpa sinyal (model ≈ rata-rata)"
    if gap > 0.30:
        return "overfitting kuat"
    if gap > 0.15:
        return "overfitting sedang"
    return "wajar"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--protocol", choices=["grup", "acak"], required=True)
    ap.add_argument("--run-acak", default=None, help="folder run protokol acak (untuk celah spasial)")
    ap.add_argument("--group", default="station")
    a = ap.parse_args()
    T5.PROTOCOL["mode"] = a.protocol
    out = os.path.join(a.run, "diagnostik_overfitting")
    os.makedirs(out, exist_ok=True)

    R = pd.read_csv(os.path.join(a.run, "semua_kombinasi.csv"), sep=None, engine="python")
    nest = os.path.join(a.run, "nested_dan_baseline.csv")
    N = pd.read_csv(nest).set_index("target") if os.path.exists(nest) else None
    RA = (pd.read_csv(os.path.join(a.run_acak, "semua_kombinasi.csv"), sep=None, engine="python")
          if a.run_acak else None)
    df = pd.read_csv(a.data, parse_dates=["date"])
    G = json.load(open(a.groups))
    grp = {k: [c for c in v if c not in T5.EXCLUDE_FEATURES and c in df] for k, v in G.items()}
    base0 = grp["spasial"] + grp["temporal"] + grp.get("morfologi_alur", [])
    spec = grp["spektral_kanal"] + grp["spektral_turunan"]
    CONFIGS = {"M0": base0, "M1": base0 + grp.get("meteorologi", []),
               "M2": base0 + grp.get("meteorologi", []) + spec,
               "PAPER": spec + grp["spasial"] + grp["temporal"]}

    rows, curves = [], {}
    for t in dict.fromkeys(R.target):
        b = pick_best(R[R.target == t])
        d = df[df[t].notna()].reset_index(drop=True)
        y = d[t].values.astype(float)
        log = T5.LOG_TARGET.get(t, True)
        yt = np.log1p(y) if log else y
        groups = d[a.group].astype(str).values
        X = d[CONFIGS[b.konfigurasi]]
        q = T5.QUANTILES.get(b.subset)
        params = json.loads(b.params)

        # 1. R² latih (model final)
        mpath = os.path.join(a.run, "model", f"model_{t}.joblib")
        if os.path.exists(mpath):
            pipe = joblib.load(mpath)["pipeline"]
        else:
            pipe = T5.fixed_pipe(b.algoritme, q, params, X.shape[1]).fit(X, yt)
        r2_train = r2_score(yt, np.ravel(pipe.predict(X)))
        r2_cv = float(b.r2_skala_log)
        row = {"target": t, "model": f"{b.algoritme} | {b.konfigurasi} | {b.subset}", "n": len(d),
               "r2_latih": r2_train, "r2_cv_global": r2_cv, "celah_latih_cv": r2_train - r2_cv}
        if N is not None and t in N.index:
            row["r2_nested"] = N.loc[t, "nested_r2_log"]
            row["optimisme_tuning"] = r2_cv - row["r2_nested"]
            row["r2_baseline"] = N.loc[t, "baseline_r2_log"]
        if RA is not None and (RA.target == t).any():
            ba = pick_best(RA[RA.target == t])
            row["r2_acak"] = ba.r2_skala_log
            row["celah_spasial_acak_minus_grup"] = ba.r2_skala_log - r2_cv if a.protocol == "grup" else np.nan
        row["diagnosis"] = verdict(row["celah_latih_cv"], row.get("r2_nested", r2_cv))

        # 4. kurva belajar
        if a.protocol == "grup":
            splits = list(GroupKFold(min(5, len(np.unique(groups)))).split(X, yt, groups))
        else:
            splits = list(KFold(5, shuffle=True, random_state=T5.SEED).split(X))
        rng = np.random.default_rng(T5.SEED)
        cur = []
        for f in FRACS:
            tr_s, va_s = [], []
            for tr, va in splits:
                if a.protocol == "grup" and f < 1:      # subsampel stasiun/klaster, bukan baris
                    ug = np.unique(groups[tr])
                    keep = rng.choice(ug, max(2, int(round(f * len(ug)))), replace=False)
                    tr = tr[np.isin(groups[tr], keep)]
                elif f < 1:
                    tr = rng.choice(tr, int(round(f * len(tr))), replace=False)
                m = T5.fixed_pipe(b.algoritme, q, params, X.shape[1]).fit(X.iloc[tr], yt[tr])
                tr_s.append(r2_score(yt[tr], np.ravel(m.predict(X.iloc[tr]))))
                va_s.append(r2_score(yt[va], np.ravel(m.predict(X.iloc[va]))))
            cur.append({"porsi_latih": f, "r2_latih": np.mean(tr_s), "r2_validasi": np.mean(va_s),
                        "r2_validasi_sd": np.std(va_s)})
        curves[t] = pd.DataFrame(cur)
        cv_last = curves[t].r2_validasi.values
        row["kurva_validasi_naik"] = bool(cv_last[-1] - cv_last[0] > 0.05)
        rows.append(row)
        print(f"{t:7s} latih={r2_train:.3f}  CV={r2_cv:.3f}  celah={r2_train - r2_cv:.3f}  -> {row['diagnosis']}",
              flush=True)

    O = pd.DataFrame(rows)
    O.round(3).to_csv(os.path.join(out, "ringkasan_overfitting.csv"), index=False)
    pd.concat({k: v for k, v in curves.items()}).round(3).to_csv(os.path.join(out, "kurva_belajar.csv"))

    n = len(curves)
    fig, axes = plt.subplots((n + 3) // 4, 4, figsize=(14, 3.3 * ((n + 3) // 4)), squeeze=False)
    for ax, (t, c) in zip(axes.ravel(), curves.items()):
        ax.plot(c.porsi_latih * 100, c.r2_latih, "o-", label="latih")
        ax.errorbar(c.porsi_latih * 100, c.r2_validasi, yerr=c.r2_validasi_sd, fmt="s-", label="validasi")
        ax.axhline(0, color="grey", lw=.6)
        ax.set_title(t, fontsize=9); ax.set_xlabel("% data latih"); ax.set_ylabel("R²")
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Kurva belajar model terbaik (protokol {a.protocol})")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kurva_belajar.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    xx = np.arange(len(O))
    ax.bar(xx - .2, O.r2_latih, .4, label="R² latih")
    ax.bar(xx + .2, O.r2_cv_global, .4, label="R² CV")
    if "r2_nested" in O:
        ax.scatter(xx + .2, O.r2_nested, c="k", zorder=3, label="R² nested")
    ax.set_xticks(xx, O.target); ax.axhline(0, color="grey", lw=.6); ax.legend()
    ax.set_title(f"Celah latih–validasi (protokol {a.protocol})")
    fig.savefig(os.path.join(out, "celah_latih_validasi.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("\n", O.round(3).to_string(index=False))
    print(f"\nSelesai -> {out}/")


if __name__ == "__main__":
    main()
