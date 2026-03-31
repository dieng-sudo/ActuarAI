from __future__ import annotations

import argparse
import pandas as pd
import joblib

from src.mortality import TGF05_Lx
from src.actuarial import Contract, single_premium, annual_premium, reserve
from src.dataset import generate_pricing_dataset, generate_reserves_dataset
from src.ml import train_models_pricing, train_models_reserves


def parse_args():
    p = argparse.ArgumentParser(
        description="ActuarAI - Comparaison Actuariel vs ML (TGF05, rente différée)."
    )
    p.add_argument("--x", type=int, required=True, help="Age à la souscription")
    p.add_argument("--m", type=int, required=True, help="Nombre de primes (début d'année)")
    p.add_argument("--m_prime", type=int, required=True, help="Différé m' (doit vérifier m <= m')")
    p.add_argument("--n", type=int, required=True, help="Durée rente (nb paiements max)")
    p.add_argument("--i", type=float, required=True, help="Taux technique (ex: 0.02)")
    p.add_argument("--A", type=float, required=True, help="Montant rente annuelle")
    p.add_argument("--birth_year", type=int, required=True, help="Année de naissance (génération)")
    p.add_argument("--t", type=int, default=0, help="Temps t pour la réserve (par défaut 0)")
    p.add_argument("--N", type=int, default=None, help="Taille dataset ML (1..1000). Si fourni avec --train, régénère + réentraîne.")
    p.add_argument("--train", action="store_true", help="Régénérer dataset ML (taille N) et ré-entraîner les modèles avant calcul.")
    p.add_argument("--seed", type=int, default=42, help="Seed aléatoire pour génération dataset/entrainement")
    return p.parse_args()


def main():
    args = parse_args()

    table = TGF05_Lx("data/TGF05-TGH05.xlsx", sheet_name="TGF05")


    c = Contract(
        x=args.x,
        m=args.m,
        m_prime=args.m_prime,
        n=args.n,
        i=args.i,
        A=args.A,
        birth_year=args.birth_year,
    )

# === Option : ré-entrainement ML on-the-fly (exigence projet : choix N) ===
if args.train:
    if args.N is None or not (1 <= args.N <= 1000):
        raise SystemExit("Avec --train, il faut fournir --N entre 1 et 1000.")
    # Génération datasets
    generate_pricing_dataset(table, N=args.N, seed=args.seed, out_path="data/dataset_pricing.csv")
    generate_reserves_dataset(table, N_contracts=args.N, seed=args.seed, out_path="data/dataset_reserves.csv", t_per_contract=10)
    # Entraînement modèles (au moins 2 : Ridge + HGB)
    train_models_pricing(data_path="data/dataset_pricing.csv", out_dir="models", report_path="outputs/model_scores_pricing.csv", seed=args.seed)
    train_models_reserves(data_path="data/dataset_reserves.csv", out_dir="models", report_path="outputs/model_scores_reserves.csv", seed=args.seed)

    # === Actuariel ===
    sp_act = single_premium(c, table)
    ap_act = annual_premium(c, table)
    vt_act = reserve(c, table, args.t)

    # === ML (chargement modèles) ===
    m_sp = joblib.load("models/hgb_single_premium_act.joblib")
    m_ap = joblib.load("models/hgb_annual_premium_act.joblib")
    m_vt = joblib.load("models/hgb_reserve_act.joblib")

    X_price = pd.DataFrame([{
        "x": args.x,
        "m": args.m,
        "m_prime": args.m_prime,
        "n": args.n,
        "i": args.i,
        "A": args.A,
        "birth_year": args.birth_year,
    }])

    X_res = pd.DataFrame([{
        **X_price.iloc[0].to_dict(),
        "t": args.t,
    }])

    sp_ml = float(m_sp.predict(X_price)[0])
    ap_ml = float(m_ap.predict(X_price)[0])
    vt_ml = float(m_vt.predict(X_res)[0])

    # === Tableau comparatif ===
    rows = [
        {"quantite": "Prime unique", "actuariel": sp_act, "ml_hgb": sp_ml, "ecart_ml-act": sp_ml - sp_act},
        {"quantite": "Prime annuelle", "actuariel": ap_act, "ml_hgb": ap_ml, "ecart_ml-act": ap_ml - ap_act},
        {"quantite": f"Réserve V_{args.t}", "actuariel": vt_act, "ml_hgb": vt_ml, "ecart_ml-act": vt_ml - vt_act},
    ]
    out = pd.DataFrame(rows)

    pd.set_option("display.max_columns", 10)
    pd.set_option("display.width", 120)
    print("\n=== Inputs ===")
    print(vars(args))

    print("\n=== Comparaison Actuariel vs ML (HGB) ===")
    print(out.to_string(index=False))

    print("\n(Info) Tu peux tester plusieurs t via --t 0,1,5,...,m'+n")


if __name__ == "__main__":
    main()

