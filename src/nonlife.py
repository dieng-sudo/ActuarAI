# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class NonLifeContract:
    """
    Contrat NON-LIFE simple (modèle fréquence-sévérité).
    - exposure : exposition (en années), ex: 1.0
    - loading : chargement (sécurité + frais), ex: 0.15 pour +15%
    - age, region, bonus, vehicle_value : features tarifaires (exemples)
    """
    exposure: float = 1.0
    loading: float = 0.15
    age: int = 35
    region: int = 0          # 0..3
    bonus: float = 1.0       # bonus-malus (0.5..1.5)
    vehicle_value: float = 15000.0


def rating_frequency(c: NonLifeContract) -> float:
    """
    Lambda (fréquence attendue annuelle) en fonction des features.
    Modèle multiplicatif simple (illustratif).
    """
    base = 0.12  # fréquence moyenne annuelle
    f_age = 1.35 if c.age < 25 else (1.10 if c.age < 35 else (1.00 if c.age < 60 else 1.15))
    f_region = [1.00, 1.10, 1.25, 1.05][int(np.clip(c.region, 0, 3))]
    f_bonus = float(np.clip(c.bonus, 0.5, 1.5))
    lam = base * f_age * f_region * f_bonus
    return float(max(0.001, lam))


def rating_severity_mean(c: NonLifeContract) -> float:
    """
    Sévérité moyenne (coût moyen par sinistre).
    """
    base = 1800.0
    # véhicule plus cher => sinistres plus chers (ex: pièces/valeur)
    f_value = 0.75 + 0.00002 * float(np.clip(c.vehicle_value, 5000.0, 60000.0))
    sev_mean = base * f_value
    return float(max(200.0, sev_mean))


def expected_pure_premium(c: NonLifeContract) -> float:
    """
    Prime pure = E[N]*E[Z] avec N ~ Poisson(lambda * exposure),
    et Z une sévérité de moyenne sev_mean.
    """
    lam = rating_frequency(c)
    sev_mean = rating_severity_mean(c)
    return float((lam * c.exposure) * sev_mean)


def expected_loaded_premium(c: NonLifeContract) -> float:
    """
    Prime commerciale = (1 + loading) * prime pure
    """
    pp = expected_pure_premium(c)
    return float((1.0 + float(c.loading)) * pp)


def simulate_aggregate_loss(
    c: NonLifeContract,
    seed: int = 42,
    sev_shape: float = 2.0,
) -> float:
    """
    Simule un sinistre agrégé S = sum_{j=1..N} Z_j
    - N ~ Poisson(lambda * exposure)
    - Z_j ~ Gamma(k=sev_shape, theta=sev_mean/k)
      => E[Z] = sev_mean
    """
    rng = np.random.default_rng(seed)
    lam = rating_frequency(c) * float(c.exposure)
    sev_mean = rating_severity_mean(c)

    N = rng.poisson(lam)
    if N <= 0:
        return 0.0

    k = float(max(0.5, sev_shape))
    theta = float(sev_mean / k)
    Z = rng.gamma(shape=k, scale=theta, size=N)
    return float(Z.sum())
