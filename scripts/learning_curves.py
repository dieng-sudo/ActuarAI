# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre GUI
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _make_models(seed: int):
    # Ridge (baseline)
    ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0, random_state=seed)),
    ])

    # HGB (model principal)
    hgb = HistGradientBoostingRegressor(
        random_state=seed,
        max_depth=None,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=0.0,
    )

    return {
        "ridge": ridge,
        "hgb": hgb,
    }


def _plot_learning_curve(
    X: pd.DataFrame,
    y: pd.Series,
    model,
    title: str,
    out_png: Path,
    train_sizes: np.ndarray,
    cv,
) -> pd.DataFrame:
    """
    Trace learning curve avec MAE (via scoring neg_mean_absolute_error),
    et renvoie un DataFrame des points (train_size, train_mae, val_mae).
    """
    sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        train_sizes=train_sizes,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    train_mae = -train_scores.mean(axis=1)
    val_mae = -val_scores.mean(axis=1)

    fig = plt.figure(figsize=(8, 5), dpi=150)
    ax = fig.add_subplot(111)
    ax.set_title(title)
    ax.set_xlabel("Taille d'entraînement")
    ax.set_ylabel("MAE")

    ax.plot(sizes, train_mae, label="Train MAE")
    ax.plot(sizes, val_mae, label="Validation MAE")
    ax.legend()
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    return pd.DataFrame({
        "train_size": sizes,
        "train_mae": train_mae,
        "val_mae": val_mae,
    })


def _final_fit_eval(X, y, model, test_size: float, seed: int):
    """
    Fit simple train/test split pour donner des métriques globales:
    MAE / RMSE / R2.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    rng.shuffle(idx)

    n_test = int(np.floor(test_size * len(X)))
    n_test = max(1, n_test)

    test_idx = idx[:n_test]
    train_idx = idx[n_test:]

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": _rmse(y_test, pred),
        "r2": float(r2_score(y_test, pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pricing", default="data/dataset_pricing.csv", help="Dataset pricing")
    ap.add_argument("--reserves", default="data/dataset_reserves.csv", help="Dataset reserves")
    ap.add_argument("--outdir", default="outputs", help="Dossier de sortie")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--points", type=int, default=8, help="Nb de points de train_sizes")
    args = ap.parse_args()

    outdir = _ensure_dir(args.outdir)

    # CV: ShuffleSplit => max train = (1 - test_size) * n
    cv = ShuffleSplit(n_splits=5, test_size=args.test_size, random_state=args.seed)

    def make_train_sizes(n: int) -> np.ndarray:
        """
        IMPORTANT:
        Avec ShuffleSplit, la taille max d'entraînement dans chaque split est:
        n_max_train = floor((1 - test_size) * n)

        Donc train_sizes doit être <= n_max_train.
        """
        n_max_train = int(np.floor((1.0 - args.test_size) * n))
        n_max_train = max(5, n_max_train)

        lo = max(50, int(0.1 * n_max_train))
        hi = max(lo + 1, int(0.95 * n_max_train))
        hi = min(hi, n_max_train)

        sizes = np.linspace(lo, hi, args.points, dtype=int)
        sizes = np.unique(sizes)  # évite doublons
        return sizes

    models = _make_models(args.seed)

    rows_summary = []
    lc_tables = []

    # ------------------------
    # 1) PRIME ANNUELLE
    # ------------------------
    dfp = pd.read_csv(args.pricing)
    target_ap = "annual_premium_act"
    feats_p = ["x", "m", "m_prime", "n", "i", "A", "birth_year"]

    Xp = dfp[feats_p].copy()
    yp = dfp[target_ap].copy()

    train_sizes_p = make_train_sizes(len(Xp))

    for name, model in models.items():
        out_png = outdir / f"learning_curve_annual_premium_{name}.png"

        lc_df = _plot_learning_curve(
            Xp, yp, model,
            title=f"Learning curve – Prime annuelle – {name.upper()}",
            out_png=out_png,
            train_sizes=train_sizes_p,
            cv=cv,
        )
        lc_df.insert(0, "task", "annual_premium")
        lc_df.insert(1, "model", name)
        lc_tables.append(lc_df)

        metrics = _final_fit_eval(Xp, yp, model, test_size=args.test_size, seed=args.seed)
        rows_summary.append({
            "task": "annual_premium",
            "model": name,
            **metrics,
            "out_png": str(out_png),
        })

    # ------------------------
    # 2) RESERVE V_t
    # ------------------------
    dfr = pd.read_csv(args.reserves)
    target_vt = "reserve_act"
    feats_r = ["x", "m", "m_prime", "n", "i", "A", "birth_year", "t"]

    Xr = dfr[feats_r].copy()
    yr = dfr[target_vt].copy()

    train_sizes_r = make_train_sizes(len(Xr))

    for name, model in models.items():
        out_png = outdir / f"learning_curve_reserve_{name}.png"

        lc_df = _plot_learning_curve(
            Xr, yr, model,
            title=f"Learning curve – Réserve V_t – {name.upper()}",
            out_png=out_png,
            train_sizes=train_sizes_r,
            cv=cv,
        )
        lc_df.insert(0, "task", "reserve")
        lc_df.insert(1, "model", name)
        lc_tables.append(lc_df)

        metrics = _final_fit_eval(Xr, yr, model, test_size=args.test_size, seed=args.seed + 1)
        rows_summary.append({
            "task": "reserve",
            "model": name,
            **metrics,
            "out_png": str(out_png),
        })

    # Export CSV
    summary = pd.DataFrame(rows_summary)
    summary_path = outdir / "learning_curves_summary.csv"
    summary.to_csv(summary_path, index=False)

    all_lc = pd.concat(lc_tables, ignore_index=True)
    all_lc_path = outdir / "learning_curves_points.csv"
    all_lc.to_csv(all_lc_path, index=False)

    print("OK ✅ Learning curves générées.")
    print(f"- {summary_path}")
    print(f"- {all_lc_path}")
    print(f"- PNGs dans {outdir}/")


if __name__ == "__main__":
    main()
