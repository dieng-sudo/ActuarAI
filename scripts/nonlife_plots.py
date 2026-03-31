# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # important: pas d'UI matplotlib
import matplotlib.pyplot as plt


def _find_model(models_dir: str, target: str, prefer: str = "hgb") -> Path | None:
    """
    Essaie de retrouver un modèle correspondant au target.
    On cherche d'abord prefer (hgb), sinon ridge, via glob.
    """
    mdir = Path(models_dir)
    if not mdir.exists():
        return None

    # patterns robustes (selon comment tu as nommé les joblib)
    patterns = [
        f"*{prefer}*{target}*.joblib",
        f"*{prefer}*{target}*.pkl",
        f"*{prefer}*{target}*.sav",
    ]
    for pat in patterns:
        hits = list(mdir.glob(pat))
        if hits:
            return hits[0]

    # fallback ridge
    for pat in [f"*ridge*{target}*.joblib", f"*ridge*{target}*.pkl", f"*ridge*{target}*.sav"]:
        hits = list(mdir.glob(pat))
        if hits:
            return hits[0]

    return None


def generate_nonlife_plots(
    data_path: str = "data/dataset_nonlife.csv",
    models_dir: str = "models",
    out_dir: str = "outputs",
    max_points_scatter: int = 2500,
) -> dict[str, str]:
    """
    Génère des figures NON-LIFE:
    - histogramme agg_loss
    - scatter actuariel vs ML pour pure_premium, loaded_premium (si modèles trouvés)

    Retourne dict {nom: chemin_png}.
    """
    out = {}
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    # Colonnes cibles possibles
    targets = [c for c in ["pure_premium", "loaded_premium", "agg_loss"] if c in df.columns]

    # Features = toutes les colonnes numériques sauf targets
    feature_cols = [c for c in df.columns if c not in targets]
    # garde seulement colonnes numériques
    X = df[feature_cols].copy()
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 1) Histogramme agg_loss
    if "agg_loss" in df.columns:
        y = pd.to_numeric(df["agg_loss"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        fig = plt.figure(figsize=(8, 4.5), dpi=140)
        ax = fig.add_subplot(111)
        ax.hist(y.values, bins=60)
        ax.set_title("NON-LIFE — Distribution de la perte agrégée (agg_loss)")
        ax.set_xlabel("agg_loss")
        ax.set_ylabel("Fréquence")
        png = outp / "nonlife_hist_agg_loss.png"
        fig.tight_layout()
        fig.savefig(png)
        plt.close(fig)
        out["hist_agg_loss"] = str(png)

    # Helper scatter
    def _scatter_true_pred(target: str):
        y_true = pd.to_numeric(df[target], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        # aligne X avec y_true (mêmes index)
        idx = y_true.index
        Xsub = X.loc[idx]

        # sous-échantillonnage pour lisibilité
        if len(y_true) > max_points_scatter:
            take = np.random.RandomState(0).choice(len(y_true), size=max_points_scatter, replace=False)
            y_true_s = y_true.iloc[take]
            Xsub_s = Xsub.iloc[take]
        else:
            y_true_s = y_true
            Xsub_s = Xsub

        model_path = _find_model(models_dir, target, prefer="hgb")
        if model_path is None:
            return None

        model = joblib.load(model_path)
        y_pred = model.predict(Xsub_s)

        fig = plt.figure(figsize=(6.2, 6.2), dpi=140)
        ax = fig.add_subplot(111)
        ax.scatter(y_true_s.values, y_pred, s=10, alpha=0.45)
        mn = float(min(np.min(y_true_s.values), np.min(y_pred)))
        mx = float(max(np.max(y_true_s.values), np.max(y_pred)))
        ax.plot([mn, mx], [mn, mx])  # diagonale
        ax.set_title(f"NON-LIFE — Actuariel vs ML (HGB) : {target}")
        ax.set_xlabel(f"{target} (actuariel)")
        ax.set_ylabel(f"{target} (ML prédite)")
        png = outp / f"nonlife_scatter_{target}_hgb.png"
        fig.tight_layout()
        fig.savefig(png)
        plt.close(fig)
        return str(png)

    # 2) Scatter pour pure & loaded premiums
    for tgt in ["pure_premium", "loaded_premium"]:
        if tgt in df.columns:
            p = _scatter_true_pred(tgt)
            if p is not None:
                out[f"scatter_{tgt}"] = p

    return out


if __name__ == "__main__":
    paths = generate_nonlife_plots()
    print("OK ✅ NON-LIFE plots générés :")
    for k, v in paths.items():
        print(f"- {k}: {v}")
