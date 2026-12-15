#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAHAP 5b – NESTED CV + BASELINE untuk model terbaik (tanpa mengulang tahap 5)
============================================================================
Membaca semua_kombinasi.csv dari run tahap 5 (yang dijalankan dengan
--no-nested), memilih model terbaik per target dengan aturan yang sama, lalu:
  1. Nested CV  : Optuna diulang di DALAM setiap lipatan (data uji tidak pernah
                  terlihat saat tuning) -> estimasi akurasi tanpa bias.
  2. Baseline   : prediksi = rata-rata stasiun/grup di data latih (tanpa fitur);
                  untuk protokol grup, stasiun uji tidak ada di data latih
                  sehingga baseline = rata-rata global data latih.
  3. Ulangan    : (protokol acak) nested CV diulang dengan beberapa seed
                  -> rata-rata ± simpangan baku.
Lipatan identik dengan tahap 5 (LOSO untuk 'grup', KFold(5, seed) untuk 'acak').

Letakkan di folder yang sama dengan tahap5_pemodelan.py.
Penggunaan:
  python tahap5b_nested.py --data hasil_tahap3/dataset_latih_w1.csv \
      --groups hasil_tahap3/grup_fitur.json --run hasil_tahap5_grup --protocol grup
  python tahap5b_nested.py --data ... --groups ... --run hasil_tahap5_acak --protocol acak --repeats 3
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut

import tahap5_pemodelan as T5


def pick_best(R):
    """Aturan sama dgn tahap 5: algoritme terbaik di M2, lalu skor tertinggi di M2/PAPER."""
    best_alg = R[R.konfigurasi == "M2"].sort_values("skor", ascending=False).algoritme.iloc[0]
    c = R[R.konfigurasi.isin(["M2", "PAPER"]) & (R.algoritme == best_alg)]
    return c.sort_values("skor", ascending=False).iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--run", required=True, help="folder keluaran tahap 5 yang berisi semua_kombinasi.csv")
    ap.add_argument("--protocol", choices=["grup", "acak"], required=True)
    ap.add_argument("--group", default="station")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--repeats", type=int, default=1, help="ulangan seed (berguna untuk protokol acak)")
    ap.add_argument("--targets", nargs="*", default=None)
    a = ap.parse_args()
    T5.PROTOCOL["mode"] = a.protocol

    R = pd.read_csv(os.path.join(a.run, "semua_kombinasi.csv"), sep=None, engine="python")
    df = pd.read_csv(a.data, parse_dates=["date"])
    G = json.load(open(a.groups))
    grp = {k: [c for c in v if c not in T5.EXCLUDE_FEATURES and c in df] for k, v in G.items()}
    base0 = grp["spasial"] + grp["temporal"] + grp.get("morfologi_alur", [])
    spec = grp["spektral_kanal"] + grp["spektral_turunan"]
    CONFIGS = {"M0": base0, "M1": base0 + grp.get("meteorologi", []),
               "M2": base0 + grp.get("meteorologi", []) + spec,
               "PAPER": spec + grp["spasial"] + grp["temporal"]}

    out_rows, t0 = [], time.time()
    targets = a.targets or list(dict.fromkeys(R.target))
    for t in targets:
        Rt = R[R.target == t]
        if Rt.empty:
            continue
        b = pick_best(Rt)
        d = df[df[t].notna()].reset_index(drop=True)
        y = d[t].values.astype(float)
        log = T5.LOG_TARGET.get(t, True)
        yt = np.log1p(y) if log else y
        inv = np.expm1 if log else (lambda v: v)
        groups = d[a.group].astype(str).values
        X = d[CONFIGS[b.konfigurasi]]
        q = T5.QUANTILES.get(b.subset)
        print(f"\n=== {t}: {b.algoritme} | {b.konfigurasi} | {b.subset}  (n={len(d)}) ===", flush=True)

        rep = []
        for r in range(a.repeats):
            seed = T5.SEED + r
            if a.protocol == "acak":
                splits = list(KFold(5, shuffle=True, random_state=seed).split(d))
            else:
                splits = list(LeaveOneGroupOut().split(d, yt, groups))
            pn = np.full(len(yt), np.nan)
            pb = np.full(len(yt), np.nan)
            for tr, te in splits:
                pp, _ = T5.tune(b.algoritme, q, X.iloc[tr], yt[tr], groups[tr], a.trials, seed=seed)
                pipe = T5.fixed_pipe(b.algoritme, q, pp, X.shape[1]).fit(X.iloc[tr], yt[tr])
                pn[te] = np.ravel(pipe.predict(X.iloc[te]))
                gm = pd.Series(yt[tr]).groupby(groups[tr]).mean()
                pb[te] = pd.Series(groups[te]).map(gm).fillna(yt[tr].mean()).values
            m = T5.metrics(y, inv(pn), int(b.n_fitur))
            mb = T5.metrics(y, inv(pb), 1)
            rep.append({"nested_r2": m["r2"], "nested_r2_log": r2_score(yt, pn), "nested_rmse": m["rmse"],
                        "baseline_r2": mb["r2"], "baseline_r2_log": r2_score(yt, pb)})
            print(f"  ulangan {r + 1}: nested R²={m['r2']:.3f} (log {rep[-1]['nested_r2_log']:.3f}) | "
                  f"baseline R²={mb['r2']:.3f} (log {rep[-1]['baseline_r2_log']:.3f})", flush=True)
        rp = pd.DataFrame(rep)
        row = {"target": t, "protokol": a.protocol, "model": f"{b.algoritme} | {b.konfigurasi} | {b.subset}",
               "n": len(d), "global_r2": b.r2, "global_r2_log": b.r2_skala_log}
        for c in rp:
            row[c] = rp[c].mean()
            if a.repeats > 1:
                row[c + "_sd"] = rp[c].std()
        row["optimisme_r2_log"] = row["global_r2_log"] - row["nested_r2_log"]
        row["selisih_vs_baseline_log"] = row["nested_r2_log"] - row["baseline_r2_log"]
        out_rows.append(row)
        pd.DataFrame(out_rows).to_csv(os.path.join(a.run, "nested_dan_baseline.csv"), index=False)

    O = pd.DataFrame(out_rows)
    print("\n", O.round(3).to_string(index=False))
    print(f"\nSelesai dalam {(time.time() - t0) / 60:.1f} menit -> {a.run}/nested_dan_baseline.csv")


if __name__ == "__main__":
    main()
