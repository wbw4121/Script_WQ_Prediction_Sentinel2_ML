#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TAHAP 5 – PEMODELAN, VALIDASI, ABLASI & INTERPRETASI
===================================================
Mengadaptasi kerangka Zhang & Liu (2025) dengan validasi spasial.

Untuk setiap target:
  5.1  Konfigurasi fitur (ablasi untuk Tujuan 4):
         M0    = spasial + temporal + morfologi (lebar, jarak alur)
         M1    = M0 + meteorologi ERA5
         M2    = M1 + spektral (12 kanal + 29 turunan)            [model utama]
         PAPER = 45 fitur Zhang & Liu (spektral + lat/lon + sin/cos bulan)
       Seleksi Spearman 25/50/75 % (M2 & PAPER) dilakukan DI DALAM fold.
  5.2  Algoritme: MLR, PLS, Elastic Net, KNN, SVR, RF, LightGBM, XGBoost, MLP
       (CatBoost opsional: tambahkan --algos ... CAT)
  5.3  Tuning hiperparameter: Optuna (TPE, Bayesian) + MedianPruner, objektif
       = R² GroupKFold(5) berbasis stasiun pada skala log
  5.4  Evaluasi semua kombinasi dengan Leave-One-Station-Out (LOSO);
       skor gabungan berbobot (adj R² .30, RMSE .25, MAE .20, MAPE .15, MedAE .10);
       uji Wilcoxon (RMSE per stasiun) untuk model teratas
  5.5  Model terbaik: nested LOSO (Optuna diulang di tiap fold = estimasi jujur),
       pembanding validasi acak 5-fold dan temporal; akurasi per kelas lebar & musim
  5.6  Interpretasi: SHAP (model pohon) / permutation importance, dikelompokkan
       per grup fitur (Tujuan 3)
  5.7  Simpan model final (dilatih pada seluruh data) untuk tahap prediksi

Penggunaan:
  python tahap5_pemodelan.py --data hasil_tahap3/dataset_latih_w1.csv \
      --groups hasil_tahap3/grup_fitur.json --out hasil_tahap5 [--trials 30] \
      [--targets TSS COD] [--algos RF LGBM] [--no-nested] [--skala log|normal]

  Skala target normal (tanpa log) -> WAJIB folder keluaran terpisah:
  python tahap5_pemodelan.py ... --skala normal --out hasil_tahap5_normal
"""
import argparse
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, median_absolute_error,
                             r2_score)
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================== KONFIGURASI =================================
TARGETS = ["TSS", "COD", "BOD", "DO", "pH", "TDS", "Nitrat", "Amonia"]
LOG_TARGET = {t: t != "pH" for t in TARGETS}         # transformasi log1p kecuali pH
# Skala target bisa diubah lewat argumen --skala:
#   log    = log1p untuk semua target kecuali pH (bawaan)
#   normal = semua target dilatih pada skala asli (tanpa transformasi)
# Metrik r2/rmse/mae/... SELALU dihitung pada skala asli (prediksi di-balik dulu),
# jadi hasil run 'log' dan 'normal' bisa dibandingkan langsung lewat kolom r2.


def set_skala(skala):
    """Atur LOG_TARGET global sesuai pilihan skala ('log' atau 'normal')."""
    for t in LOG_TARGET:
        LOG_TARGET[t] = (skala == "log") and t != "pH"


def baca_skala_run(run_dir):
    """Baca skala target yang dipakai sebuah folder hasil tahap 5 (bawaan 'log')."""
    f = os.path.join(run_dir, "skala_target.json")
    if os.path.exists(f):
        return json.load(open(f)).get("skala", "log")
    return "log"
ALGOS = ["MLR", "PLS", "EN", "KNN", "SVR", "RF", "LGBM", "XGB", "MLP"]   # "CAT" opsional
QUANTILES = {"25%": 0.75, "50%": 0.50, "75%": 0.25}  # simpan fitur dg |ρ| >= kuantil
WEIGHTS = {"adj_r2": .30, "rmse": .25, "mae": .20, "mape": .15, "medae": .10}
INNER_FOLDS = 3                     # fold GroupKFold untuk tuning
TEMPORAL_CUTOFF = "2025-07-01"      # validasi temporal: latih < cutoff, uji >= cutoff
SEED = 42
N_JOBS = -1
EXCLUDE_FEATURES = ["segment"]      # ID kategorik, bukan besaran fisik

# ======================= SELEKSI FITUR DI DALAM FOLD ========================


class SpearmanSelector(BaseEstimator, TransformerMixin):
    """Pilih fitur dengan |Spearman ρ| >= kuantil q (dihitung hanya pada data latih)."""

    def __init__(self, q=None):
        self.q = q

    def fit(self, X, y):
        X = pd.DataFrame(X)
        if self.q is None:
            self.keep_ = np.arange(X.shape[1])
            return self
        rho = X.rank().corrwith(pd.Series(stats.rankdata(y), index=X.index)).abs().fillna(0).values
        self.keep_ = np.where(rho >= np.quantile(rho, self.q))[0]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]

class ClipPLS(PLSRegression):
    """PLS yang memangkas n_components ke jumlah fitur hasil seleksi di dalam fold."""

    def fit(self, X, y):
        self.n_components = int(min(self.n_components, X.shape[1], X.shape[0] - 1))
        return super().fit(X, y)


# ============================ RUANG HIPERPARAMETER ==========================


def make_model(name, trial=None, params=None, n_feat=10):
    p = params if params is not None else {}
    s = trial.suggest_float if trial else None
    i = trial.suggest_int if trial else None
    c = trial.suggest_categorical if trial else None

    def g(key, fn, *args, **kw):
        if trial is not None:
            p[key] = fn(key, *args, **kw)
        return p[key]

    scale = False
    if name == "RF":
        m = RandomForestRegressor(n_estimators=g("n_estimators", i, 100, 600, step=50),
                                  max_depth=g("max_depth", i, 3, 25),
                                  min_samples_leaf=g("min_samples_leaf", i, 1, 10),
                                  max_features=g("max_features", s, 0.2, 1.0),
                                  n_jobs=N_JOBS, random_state=SEED)
    elif name == "LGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=g("n_estimators", i, 100, 1000, step=50),
                              learning_rate=g("learning_rate", s, 0.01, 0.2, log=True),
                              num_leaves=g("num_leaves", i, 8, 64),
                              min_child_samples=g("min_child_samples", i, 5, 50),
                              subsample=g("subsample", s, 0.5, 1.0), subsample_freq=1,
                              colsample_bytree=g("colsample_bytree", s, 0.4, 1.0),
                              reg_lambda=g("reg_lambda", s, 1e-3, 10, log=True),
                              n_jobs=N_JOBS, random_state=SEED, verbosity=-1)
    elif name == "XGB":
        import xgboost as xgb
        m = xgb.XGBRegressor(n_estimators=g("n_estimators", i, 100, 1000, step=50),
                             learning_rate=g("learning_rate", s, 0.01, 0.2, log=True),
                             max_depth=g("max_depth", i, 2, 8),
                             min_child_weight=g("min_child_weight", s, 1, 10),
                             subsample=g("subsample", s, 0.5, 1.0),
                             colsample_bytree=g("colsample_bytree", s, 0.4, 1.0),
                             reg_lambda=g("reg_lambda", s, 1e-3, 10, log=True),
                             n_jobs=N_JOBS, random_state=SEED, verbosity=0)
    elif name == "CAT":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=g("iterations", i, 200, 800, step=100),
                              learning_rate=g("learning_rate", s, 0.01, 0.2, log=True),
                              depth=g("depth", i, 3, 8),
                              l2_leaf_reg=g("l2_leaf_reg", s, 1, 10, log=True),
                              random_seed=SEED, verbose=0, thread_count=N_JOBS)
    elif name == "SVR":
        m, scale = SVR(C=g("C", s, 0.1, 100, log=True), gamma=g("gamma", s, 1e-4, 1, log=True),
                       epsilon=g("epsilon", s, 0.01, 0.5, log=True)), True
    elif name == "KNN":
        m, scale = KNeighborsRegressor(n_neighbors=g("n_neighbors", i, 3, 30),
                                       weights=g("weights", c, ["uniform", "distance"])), True
    elif name == "PLS":
        m, scale = ClipPLS(n_components=g("n_components", i, 1, max(1, min(15, n_feat)))), True
    elif name == "MLR":
        m, scale = LinearRegression(), True
    elif name == "MLP":
        nl = g("n_layers", i, 1, 2)
        units = g("units", i, 8, 128, log=True)
        m, scale = MLPRegressor(hidden_layer_sizes=(units,) * nl,
                                alpha=g("alpha", s, 1e-5, 1e-1, log=True),
                                learning_rate_init=g("learning_rate_init", s, 1e-4, 1e-2, log=True),
                                early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                max_iter=2000, random_state=SEED), True
    elif name == "EN":
        m, scale = ElasticNet(alpha=g("alpha", s, 1e-4, 1, log=True),
                              l1_ratio=g("l1_ratio", s, 0.0, 1.0), max_iter=5000), True
    else:
        raise ValueError(name)
    return m, scale, p


def make_pipe(name, q, trial=None, params=None, n_feat=10):
    model, scale, p = make_model(name, trial, dict(params) if params else None, n_feat)
    steps = [("imp", SimpleImputer(strategy="median")), ("sel", SpearmanSelector(q))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("m", model))
    return Pipeline(steps), p

# ================================ METRIK ====================================


def metrics(y, yhat, p):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float).ravel()
    n = len(y)
    r2 = r2_score(y, yhat)
    nz = y > 0
    return {"n": n, "r2": r2,
            "adj_r2": 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1),
            "rmse": np.sqrt(mean_squared_error(y, yhat)), "mae": mean_absolute_error(y, yhat),
            "mape": 100 * np.mean(np.abs((y[nz] - yhat[nz]) / y[nz])) if nz.any() else np.nan,
            "medae": median_absolute_error(y, yhat)}


def weighted_score(df):
    """Normalisasi min–maks per target lalu bobot paper (lebih tinggi = lebih baik)."""
    sc = np.zeros(len(df))
    for k, w in WEIGHTS.items():
        v = df[k].astype(float)
        rng = v.max() - v.min()
        z = (v - v.min()) / rng if rng > 0 else pd.Series(1.0, index=v.index)
        sc += w * (z if k == "adj_r2" else 1 - z).fillna(0).values
    return sc

# ============================ TUNING (OPTUNA) ===============================


PROTOCOL = {"mode": "grup"}            # diisi dari argumen --protocol


def tune(name, q, X, yt, groups, n_trials, seed=SEED):
    if PROTOCOL["mode"] == "acak":       # setara paper: fold acak, stasiun boleh bocor
        splits = list(KFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X))
    else:
        gkf = GroupKFold(n_splits=min(INNER_FOLDS, len(np.unique(groups))))
        splits = list(gkf.split(X, yt, groups))
    if name == "MLR":                     # tanpa hiperparameter -> cukup satu kali CV
        sc = [r2_score(yt[va], np.ravel(make_pipe(name, q)[0].fit(X.iloc[tr], yt[tr]).predict(X.iloc[va])))
              for tr, va in splits]
        return {}, float(np.mean(sc))

    def objective(trial):
        scores = []
        for k, (tr, va) in enumerate(splits):
            pipe, _ = make_pipe(name, q, trial=trial, n_feat=X.shape[1])
            pipe.fit(X.iloc[tr], yt[tr])
            scores.append(r2_score(yt[va], np.ravel(pipe.predict(X.iloc[va]))))
            trial.report(np.mean(scores), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return np.mean(scores)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def fixed_pipe(name, q, params, n_feat):
    pipe, _ = make_pipe(name, q, params=params, n_feat=n_feat)
    return pipe


def cv_predict(name, q, params, X, yt, splits):
    pred = np.full(len(yt), np.nan)
    nsel = []
    for tr, te in splits:
        pipe = fixed_pipe(name, q, params, X.shape[1])
        pipe.fit(X.iloc[tr], yt[tr])
        pred[te] = np.ravel(pipe.predict(X.iloc[te]))
        nsel.append(len(pipe.named_steps["sel"].keep_))
    return pred, int(np.median(nsel))

# ================================= MAIN =====================================


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", default="hasil_tahap5")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--algos", nargs="*", default=ALGOS)
    ap.add_argument("--no-nested", action="store_true")
    ap.add_argument("--group", default="station",
                    help="kolom pengelompokan validasi: 'station' (ONLIMO) atau 'cluster' (data lab)")
    ap.add_argument("--temporal-cutoff", default=TEMPORAL_CUTOFF)
    ap.add_argument("--full-grid", action="store_true",
                    help="Tahap A menjalankan SEMUA algoritme pada subset 25/50/75 %% "
                         "(±3× lebih lama; untuk uji ketahanan seleksi bertingkat)")
    ap.add_argument("--protocol", choices=["grup", "acak"], default="grup",
                    help="'grup' = tuning & evaluasi per stasiun/klaster (LOSO); "
                         "'acak' = tuning & evaluasi acak 5-fold (setara protokol paper)")
    ap.add_argument("--skala", choices=["log", "normal"], default="log",
                    help="'log' = target di-log1p kecuali pH (bawaan); 'normal' = semua target skala asli. "
                         "Pakai --out berbeda untuk tiap skala.")
    ap.add_argument("--filter-cv", action="store_true",
                    help="hanya pakai baris lolos_cv == True (data lab)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---- skala target: cegah tercampurnya cache log & normal di folder yang sama ----
    f_skala = os.path.join(a.out, "skala_target.json")
    if os.path.exists(f_skala):
        lama = json.load(open(f_skala)).get("skala", "log")
        if lama != a.skala:
            sys.exit(f"Folder {a.out} sudah berisi hasil skala '{lama}', sedangkan diminta '{a.skala}'.\n"
                     f"Gunakan --out lain (mis. {a.out}_{a.skala}) agar cache tidak tercampur.")
    elif os.path.isdir(os.path.join(a.out, "_cache")) and os.listdir(os.path.join(a.out, "_cache")) \
            and a.skala != "log":
        sys.exit(f"Folder {a.out} berisi cache lama (skala log). Gunakan --out lain untuk skala '{a.skala}'.")
    json.dump({"skala": a.skala}, open(f_skala, "w"))
    set_skala(a.skala)
    print(f"Skala target: {a.skala}  ->  log1p untuk: {[t for t, v in LOG_TARGET.items() if v] or 'tidak ada'}")
    for sub in ["model", "prediksi_loso", "gambar"]:
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)

    PROTOCOL["mode"] = a.protocol
    df = pd.read_csv(a.data, parse_dates=["date"])
    if a.filter_cv and "lolos_cv" in df:
        df = df[df["lolos_cv"].astype(str).str.lower() == "true"].reset_index(drop=True)
        print(f"Filter CV aktif: {len(df)} baris")
    G = json.load(open(a.groups))
    ex = set(EXCLUDE_FEATURES)
    grp = {k: [c for c in v if c not in ex and c in df] for k, v in G.items()}
    base0 = grp["spasial"] + grp["temporal"] + grp.get("morfologi_alur", [])
    spec = grp["spektral_kanal"] + grp["spektral_turunan"]
    CONFIGS = {"M0": base0, "M1": base0 + grp.get("meteorologi", []),
               "M2": base0 + grp.get("meteorologi", []) + spec,
               "PAPER": spec + grp["spasial"] + grp["temporal"]}
    feat2grp = {c: g for g, v in grp.items() for c in v}
    print({k: len(v) for k, v in CONFIGS.items()})

    all_rows, best_rows, abl_rows, val_rows, strat_rows, imp_rows = [], [], [], [], [], []
    t_start = time.time()

    os.makedirs(os.path.join(a.out, "_cache"), exist_ok=True)
    LISTS = {"all": all_rows, "abl": abl_rows, "val": val_rows, "strat": strat_rows, "imp": imp_rows}
    for t in a.targets:
        cache = os.path.join(a.out, "_cache", f"{t}.joblib")
        if os.path.exists(cache):                       # lanjutkan proses yang terhenti
            for k, v in joblib.load(cache).items():
                LISTS[k].extend(v)
            print(f"\n=== {t}: dimuat dari cache (hapus {cache} untuk mengulang) ===")
            continue
        n_before = {k: len(v) for k, v in LISTS.items()}
        d = df[df[t].notna()].reset_index(drop=True)
        if len(d) < 20 or d[a.group].nunique() < 4:
            print(f"\n=== {t}: data terlalu sedikit (n={len(d)}, grup={d[a.group].nunique()}) – dilewati ===")
            continue
        y = d[t].values.astype(float)
        yt = np.log1p(y) if LOG_TARGET[t] else y
        inv = (lambda v: np.expm1(v)) if LOG_TARGET[t] else (lambda v: v)
        groups = d[a.group].astype(str).values
        if a.protocol == "acak":
            loso = list(KFold(5, shuffle=True, random_state=SEED).split(d))
            print("  PROTOKOL ACAK: semua metrik 'LOSO' di bawah = CV acak 5-fold", flush=True)
        else:
            loso = list(LeaveOneGroupOut().split(d, yt, groups))
        print(f"\n=== {t}: n={len(d)}, {a.group}={len(np.unique(groups))} ===")

        # ---- 5.1–5.4 tuning + LOSO, seleksi dua tahap ----
        res = []

        def run(cfg, qn, alg):
            if any((r["konfigurasi"], r["subset"], r["algoritme"]) == (cfg, qn or "semua", alg) for r in res):
                return
            X = d[CONFIGS[cfg]]
            q = QUANTILES.get(qn)
            t0 = time.time()
            try:
                params, cv_r2 = tune(alg, q, X, yt, groups, a.trials)
                pred, nsel = cv_predict(alg, q, params, X, yt, loso)
            except Exception as e:  # algoritme tidak terpasang, dsb.
                print(f"  {cfg:5s} {qn or '-':4s} {alg:5s} GAGAL: {e}", flush=True)
                return
            m = metrics(y, inv(pred), nsel)
            m["r2_skala_log"] = r2_score(yt, pred)
            st_rmse = pd.Series(inv(pred) - y).groupby(groups).apply(lambda e: np.sqrt(np.mean(e ** 2)))
            res.append({"target": t, "konfigurasi": cfg, "subset": qn or "semua", "algoritme": alg,
                        "skala_target": "log" if LOG_TARGET[t] else "normal",
                        "n_fitur": nsel, "cv_r2_tuning_log": cv_r2, **m,
                        "params": json.dumps(params), "_pred": pred, "_strmse": st_rmse})
            ket = f" (log: {m['r2_skala_log']:.3f})" if LOG_TARGET[t] else ""
            print(f"  {cfg:5s} {qn or '-':4s} {alg:5s} LOSO R²={m['r2']:.3f}{ket} "
                  f"RMSE={m['rmse']:.3g} ({time.time() - t0:.0f}s)", flush=True)

        # Tahap A: semua algoritme pada M2, subset 50 % (atau semua subset bila --full-grid)
        for alg in a.algos:
            for qn in (QUANTILES if a.full_grid else ["50%"]):
                run("M2", qn, alg)
        if not res:
            continue
        RA = pd.DataFrame(res)
        RA = RA[RA.subset == "50%"] if not a.full_grid else RA
        RA["skor"] = weighted_score(RA)
        top = list(dict.fromkeys(RA.sort_values("skor", ascending=False).algoritme.tolist()))
        top2, best_alg = top[:2], top[0]
        print(f"  Tahap A -> 2 algoritme teratas: {top2}", flush=True)
        # Tahap B: subset lain untuk 2 teratas; PAPER & ablasi M0/M1 untuk terbaik
        for alg in top2:
            for qn in ["25%", "75%"]:
                run("M2", qn, alg)
        RM2 = pd.DataFrame(res)
        RM2["skor"] = weighted_score(RM2)
        best_alg = RM2.sort_values("skor", ascending=False).algoritme.iloc[0]
        print(f"  Tahap B -> algoritme terbaik M2: {best_alg}; uji PAPER & ablasi M0/M1", flush=True)
        for qn in QUANTILES:
            run("PAPER", qn, best_alg)
        run("M0", None, best_alg)
        run("M1", None, best_alg)
        R = pd.DataFrame(res)
        if R.empty:
            continue
        R["skor"] = weighted_score(R)
        all_rows.append(R.drop(columns=["_pred", "_strmse"]))

        # ---- model terbaik (konfigurasi utama M2; PAPER sebagai pembanding) ----
        cand = R[R.konfigurasi.isin(["M2", "PAPER"])].sort_values("skor", ascending=False)
        cand = pd.concat([cand[cand.algoritme == best_alg], cand[cand.algoritme != best_alg]])
        best, second = cand.iloc[0], cand.iloc[1] if len(cand) > 1 else None
        wil_p = np.nan
        if second is not None:
            a1, a2 = best["_strmse"].align(second["_strmse"], join="inner")
            if len(a1) >= 5 and not np.allclose(a1, a2):
                wil_p = stats.wilcoxon(a1, a2).pvalue
        print(f"  TERBAIK: {best.konfigurasi} {best.subset} {best.algoritme} (skor {best.skor:.3f}); "
              f"Wilcoxon vs {second.algoritme if second is not None else '-'} p={wil_p:.3g}")

        # ---- ablasi (Tujuan 4): algoritme & subset terbaik pada tiap konfigurasi ----
        for cfg in ["M0", "M1", "M2", "PAPER"]:
            sub = R[(R.konfigurasi == cfg) & (R.algoritme == best.algoritme)]
            if len(sub):
                r = sub.sort_values("skor", ascending=False).iloc[0]
                abl_rows.append({"target": t, "algoritme": best.algoritme, "konfigurasi": cfg,
                                 "subset": r.subset, "r2_loso": r.r2, "rmse_loso": r.rmse})

        # ---- 5.5 validasi model terbaik ----
        cfg, q, alg = best.konfigurasi, QUANTILES.get(best.subset), best.algoritme
        params = json.loads(best.params)
        X = d[CONFIGS[cfg]]
        val = {"target": t, "model": f"{alg} | {cfg} | {best.subset}",
               "wilcoxon_p_vs_kedua": wil_p, "LOSO_tuning_global_r2": best.r2,
               "LOSO_tuning_global_rmse": best.rmse}
        pred_best = best["_pred"]
        if not a.no_nested:
            pn = np.full(len(yt), np.nan)
            for tr, te in loso:
                pp, _ = tune(alg, q, X.iloc[tr], yt[tr], groups[tr], a.trials)
                pipe = fixed_pipe(alg, q, pp, X.shape[1]).fit(X.iloc[tr], yt[tr])
                pn[te] = np.ravel(pipe.predict(X.iloc[te]))
            mn = metrics(y, inv(pn), best.n_fitur)
            val.update({"LOSO_nested_r2": mn["r2"], "LOSO_nested_r2_log": r2_score(yt, pn),
                        "LOSO_nested_rmse": mn["rmse"]})
            pred_best = pn
        kf = list(KFold(5, shuffle=True, random_state=SEED).split(X))
        pr, _ = cv_predict(alg, q, params, X, yt, kf)
        mr = metrics(y, inv(pr), best.n_fitur)
        val.update({"acak5fold_r2": mr["r2"], "acak5fold_r2_log": r2_score(yt, pr), "acak5fold_rmse": mr["rmse"]})
        trm = (d.date < a.temporal_cutoff).values
        if trm.sum() > 30 and (~trm).sum() > 30:
            pipe = fixed_pipe(alg, q, params, X.shape[1]).fit(X[trm], yt[trm])
            mt = metrics(y[~trm], inv(np.ravel(pipe.predict(X[~trm]))), best.n_fitur)
            val.update({"temporal_r2": mt["r2"], "temporal_rmse": mt["rmse"], "temporal_n_uji": int((~trm).sum())})
        val_rows.append(val)

        out = d[[c for c in dict.fromkeys([a.group, "site_id", "station", "date", "season", "kelas_lebar"])
                 if c in d]].copy()
        out["obs"], out["pred_loso"] = y, inv(pred_best)
        out.to_csv(os.path.join(a.out, "prediksi_loso", f"{t}.csv"), index=False)
        for col in [c for c in ["kelas_lebar", "season"] if c in out]:
            key = out[col] if col == "kelas_lebar" else out[col].str.split("_").str[0]
            for k, g in out.groupby(key):
                if len(g) >= 10:
                    strat_rows.append({"target": t, "strata": col, "kelas": k,
                                       **metrics(g.obs, g.pred_loso, best.n_fitur)})

        # scatter obs vs pred (gaya Fig. S1)
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.scatter(out.obs, out.pred_loso, s=8, alpha=.5)
        lo, hi = np.nanmin([out.obs.min(), out.pred_loso.min()]), np.nanmax([out.obs.max(), out.pred_loso.max()])
        ax.plot([lo, hi], [lo, hi], "k--", lw=.8)
        if LOG_TARGET[t] and lo > 0:
            ax.set_xscale("log"); ax.set_yscale("log")
        mm = metrics(out.obs, out.pred_loso, best.n_fitur)
        ax.set_title(f"{t}: {alg}/{cfg}/{best.subset}\nLOSO R²={mm['r2']:.2f}, RMSE={mm['rmse']:.3g}", fontsize=9)
        ax.set_xlabel("Observasi"); ax.set_ylabel("Prediksi (LOSO)")
        fig.savefig(os.path.join(a.out, "gambar", f"scatter_{t}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # ---- 5.7 model final (seluruh data) ----
        final = fixed_pipe(alg, q, params, X.shape[1]).fit(X, yt)
        sel_feats = list(X.columns[final.named_steps["sel"].keep_])
        joblib.dump({"pipeline": final, "fitur_masukan": list(X.columns), "fitur_terpilih": sel_feats,
                     "log_target": LOG_TARGET[t], "algoritme": alg, "konfigurasi": cfg,
                     "subset": best.subset, "params": params},
                    os.path.join(a.out, "model", f"model_{t}.joblib"))

        # ---- 5.6 interpretasi ----
        Xs = pd.DataFrame(final.named_steps["sel"].transform(final.named_steps["imp"].transform(X)),
                          columns=sel_feats)
        imp = None
        if alg in ("RF", "LGBM", "XGB", "CAT"):
            try:
                import shap
                sv = shap.TreeExplainer(final.named_steps["m"]).shap_values(Xs)
                imp = pd.Series(np.abs(sv).mean(axis=0), index=sel_feats)
                metode = "SHAP"
            except Exception as e:
                print("  SHAP gagal:", e)
        if imp is None:
            from sklearn.inspection import permutation_importance
            pi = permutation_importance(final, X, yt, n_repeats=10, random_state=SEED, n_jobs=N_JOBS)
            imp = pd.Series(np.clip(pi.importances_mean, 0, None), index=X.columns)
            metode = "permutation"
        imp = 100 * imp / imp.sum() if imp.sum() > 0 else imp
        for f_, v in imp.sort_values(ascending=False).items():
            imp_rows.append({"target": t, "metode": metode, "fitur": f_, "grup": feat2grp.get(f_, "?"),
                             "kontribusi_%": v})
        top = imp.sort_values(ascending=False).head(15)[::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(top.index, top.values)
        ax.set_xlabel(f"Kontribusi {metode} (%)"); ax.set_title(f"{t}: 15 fitur teratas")
        fig.savefig(os.path.join(a.out, "gambar", f"importance_{t}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)

        # simpan bertahap (aman bila proses dihentikan)
        joblib.dump({k: v[n_before[k]:] for k, v in LISTS.items()}, cache)
        pd.concat(all_rows).to_csv(os.path.join(a.out, "semua_kombinasi.csv"), index=False)
        print(f"  selesai {t} – total waktu {(time.time() - t_start) / 60:.1f} menit")

    # ================= ringkasan lintas target =================
    if not all_rows:
        return
    allR = pd.concat(all_rows)
    allR.to_csv(os.path.join(a.out, "semua_kombinasi.csv"), index=False)
    V = pd.DataFrame(val_rows)
    V.to_csv(os.path.join(a.out, "validasi_model_terbaik.csv"), index=False)
    pd.DataFrame(strat_rows).to_csv(os.path.join(a.out, "akurasi_per_lebar_musim.csv"), index=False)
    I = pd.DataFrame(imp_rows)
    I.to_csv(os.path.join(a.out, "kontribusi_fitur.csv"), index=False)

    A = pd.DataFrame(abl_rows)
    piv = A.pivot(index="target", columns="konfigurasi", values="r2_loso") \
           .reindex(columns=["M0", "M1", "M2", "PAPER"])
    piv["ΔR2_spektral (M2−M1)"] = piv["M2"] - piv["M1"]
    piv["ΔR2_meteo (M1−M0)"] = piv["M1"] - piv["M0"]
    piv.sort_values("ΔR2_spektral (M2−M1)", ascending=False).round(3).to_csv(
        os.path.join(a.out, "ablasi_sensitivitas_parameter.csv"))

    gsum = I.groupby(["target", "grup"])["kontribusi_%"].sum().unstack(fill_value=0)
    gsum.round(1).to_csv(os.path.join(a.out, "kontribusi_per_grup.csv"))
    ax = gsum.plot.barh(stacked=True, figsize=(8, 4.5))
    ax.set_xlabel("Kontribusi (%)"); ax.set_title("Kontribusi grup fitur per target (Tujuan 3)")
    plt.legend(fontsize=7, bbox_to_anchor=(1, 1))
    plt.savefig(os.path.join(a.out, "gambar", "kontribusi_per_grup.png"), dpi=130, bbox_inches="tight")
    plt.close()

    # heatmap skor algoritme x target (setara Fig. 3 paper)
    hm = allR[allR.konfigurasi.isin(["M2"])].groupby(["algoritme", "target"]).skor.max().unstack()
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(hm.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(hm.shape[1]), hm.columns); ax.set_yticks(range(hm.shape[0]), hm.index)
    for i_ in range(hm.shape[0]):
        for j_ in range(hm.shape[1]):
            ax.text(j_, i_, f"{hm.values[i_, j_]:.2f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im, label="skor gabungan"); ax.set_title("Skor algoritme per target (M2, subset terbaik)")
    fig.savefig(os.path.join(a.out, "gambar", "heatmap_skor_algoritme.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    print("\nRingkasan validasi model terbaik:")
    print(V.round(3).to_string(index=False))
    print(f"\nSelesai dalam {(time.time() - t_start) / 60:.1f} menit -> {a.out}/")


if __name__ == "__main__":
    main()
