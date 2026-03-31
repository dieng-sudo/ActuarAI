from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd
from pathlib import Path

from src.actuarial import Contract, annual_premium, single_premium, reserve
from src.mortality import TGF05_Lx


# Grilles (conformes au sujet)
GRID_X = [20, 30, 40, 50, 60]
GRID_M = [1, 5, 10, 20, 30, 40]                 # nb primes
GRID_MPRIME = [0, 1, 5, 10, 20, 30, 40]          # différé m'
GRID_N = [1, 5, 10, 20, 30, 40, 50, 60]          # durée rente (nb paiements)
GRID_I = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025]  # taux technique
GRID_A = [50.0, 100.0, 200.0, 400.0, 800.0, 1000.0, 2000.0]  # rente annuelle


def pick_birth_years(table: TGF05_Lx, min_year: int = 1950) -> list[int]:
    """Favorise les générations récentes (souvent plus complètes)."""
    years = table.available_birth_years()
    recent = [y for y in years if y >= min_year]
    return recent if recent else years


def random_contract(rng: np.random.Generator, table: TGF05_Lx) -> Contract:
    """
    Génère un contrat aléatoire en limitant les cas invalides.
    Contrainte imposée: m <= m'
    """
    birth_years = pick_birth_years(table, min_year=1950)
    birth_year = int(rng.choice(birth_years))

    # Âge à la souscription (conforme sujet)
    x = int(rng.choice(GRID_X))

    m = int(rng.choice(GRID_M))

    # impose m <= m'
    m_prime_choices = [v for v in GRID_MPRIME if v >= m]
    m_prime = int(rng.choice(m_prime_choices))

    n = int(rng.choice(GRID_N))
    i = float(rng.choice(GRID_I))
    A = float(rng.choice(GRID_A))

    return Contract(x=x, m=m, m_prime=m_prime, n=n, i=i, A=A, birth_year=birth_year)


def generate_pricing_dataset(
    table: TGF05_Lx,
    N: int = 500,
    seed: int = 42,
    out_path: str = "data/dataset_pricing.csv",
    max_attempts: int | None = None,
) -> pd.DataFrame:
    """
    Dataset pricing:
      Features: x,m,m_prime,n,i,A,birth_year
      Targets: single_premium_act, annual_premium_act
    """
    rng = np.random.default_rng(seed)
    rows = []

    if max_attempts is None:
        max_attempts = 10 * N  # sécurité

    attempts = 0
    while len(rows) < N and attempts < max_attempts:
        attempts += 1
        c = random_contract(rng, table)
        try:
            sp = single_premium(c, table)
            ap = annual_premium(c, table)
        except Exception:
            continue

        row = asdict(c)
        row["single_premium_act"] = float(sp)
        row["annual_premium_act"] = float(ap)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df


def generate_reserves_dataset(
    table: TGF05_Lx,
    N_contracts: int = 500,
    seed: int = 123,
    out_path: str = "data/dataset_reserves.csv",
    t_per_contract: int = 10,
    max_attempts: int | None = None,
) -> pd.DataFrame:
    """
    Dataset réserves:
      Features: x,m,m_prime,n,i,A,birth_year,t
      Target: reserve_act
    """
    rng = np.random.default_rng(seed)
    rows = []

    if max_attempts is None:
        max_attempts = 10 * N_contracts

    attempts = 0
    done = 0

    while done < N_contracts and attempts < max_attempts:
        attempts += 1
        c = random_contract(rng, table)

        try:
            t_max = c.m_prime + c.n
            all_t = np.arange(0, t_max + 1)

            k = min(t_per_contract, len(all_t))
            t_samples = rng.choice(all_t, size=k, replace=False)

            for t in t_samples:
                vt = reserve(c, table, int(t))
                row = asdict(c)
                row["t"] = int(t)
                row["reserve_act"] = float(vt)
                rows.append(row)

            done += 1

        except Exception:
            continue

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df

def generate_nonlife_dataset(
    N: int = 2000,
    seed: int = 42,
    out_path: str = "data/dataset_nonlife.csv",
):
    """
    Génère un dataset NON-LIFE (fréquence-sévérité) pour ML.
    Targets:
      - pure_premium (E[S])
      - loaded_premium ((1+loading)*E[S])
      - agg_loss (réalisation simulée)
    """
    from src.nonlife import NonLifeContract, expected_pure_premium, expected_loaded_premium, simulate_aggregate_loss

    rng = np.random.default_rng(seed)
    rows = []

    for i in range(int(N)):
        c = NonLifeContract(
            exposure=float(rng.choice([0.5, 0.75, 1.0])),
            loading=float(rng.choice([0.10, 0.15, 0.20])),
            age=int(rng.integers(18, 81)),
            region=int(rng.integers(0, 4)),
            bonus=float(rng.uniform(0.5, 1.5)),
            vehicle_value=float(rng.uniform(5000.0, 60000.0)),
        )

        pp = expected_pure_premium(c)
        lp = expected_loaded_premium(c)
        agg = simulate_aggregate_loss(c, seed=seed * 100000 + i, sev_shape=2.0)

        rows.append({
            "exposure": c.exposure,
            "loading": c.loading,
            "age": c.age,
            "region": c.region,
            "bonus": c.bonus,
            "vehicle_value": c.vehicle_value,
            "pure_premium": pp,
            "loaded_premium": lp,
            "agg_loss": agg,
        })

    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
