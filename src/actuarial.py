from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from src.mortality import TGF05_Lx


@dataclass(frozen=True)
class Contract:
    x: int              # âge à la souscription
    m: int              # nb de primes (début d'année)
    m_prime: int        # différé m'
    n: int              # durée de la rente (max n paiements)
    i: float            # taux technique
    A: float            # montant de rente annuel (fin d'année)
    birth_year: int     # génération (année de naissance)

    def validate(self) -> None:
        if self.x < 0:
            raise ValueError("x doit être >= 0")
        if self.m <= 0:
            raise ValueError("m doit être >= 1")
        if self.m_prime < 0:
            raise ValueError("m' doit être >= 0")
        if self.n <= 0:
            raise ValueError("n doit être >= 1")
        if self.i < 0:
            raise ValueError("i doit être >= 0")
        if self.A < 0:
            raise ValueError("A doit être >= 0")
        if self.m > self.m_prime:
            raise ValueError("Dans ce projet on impose m <= m'.")


def v(i: float) -> float:
    return 1.0 / (1.0 + i)


def epv_benefits(c: Contract, table: TGF05_Lx) -> float:
    """
    EPV des prestations: rente A, payable en fin d'année,
    de t = m'+1 à m'+n, sous condition de survie.
    """
    c.validate()
    disc = v(c.i)
    pv = 0.0
    for k in range(1, c.n + 1):
        t = c.m_prime + k  # temps (années) jusqu'au paiement
        surv = table.tpx(c.x, t, c.birth_year)  # P(T > t)
        pv += (disc ** t) * surv
    return c.A * pv


def epv_premiums_unit(c: Contract, table: TGF05_Lx) -> float:
    """
    EPV d'une prime annuelle unitaire (1€) payée en début d'année,
    aux temps t=0..m-1, sous condition d'être en vie au début de l'année t.
    """
    c.validate()
    disc = v(c.i)
    pv = 0.0
    for t in range(0, c.m):
        # prime au début de l'année t => survie jusqu'à t
        surv = table.tpx(c.x, t, c.birth_year)
        pv += (disc ** t) * surv
    return pv


def annual_premium(c: Contract, table: TGF05_Lx) -> float:
    """Prime annuelle P par équivalence actuarielle."""
    ben = epv_benefits(c, table)
    prem_unit = epv_premiums_unit(c, table)
    if prem_unit <= 0:
        raise ValueError("EPV(primes unitaires) <= 0, impossible de déterminer P.")
    P = ben / prem_unit
    if not isfinite(P):
        raise ValueError("Prime non finie.")
    return float(P)


def single_premium(c: Contract, table: TGF05_Lx) -> float:
    """Prime unique payée à t=0 (optionnel, utile pour checks)."""
    c.validate()
    return float(epv_benefits(c, table))


def epv_future_benefits_at_t(c: Contract, table: TGF05_Lx, t: int) -> float:
    """
    EPV à la date t (juste après prime à t) des prestations futures,
    conditionnellement au fait d'être en vie à t.

    Les paiements de rente sont en fin d'année: dates calendrier u = m'+1 ... m'+n.
    À la date t, les paiements futurs sont ceux avec u > t.
    """
    c.validate()
    if t < 0:
        raise ValueError("t doit être >= 0")

    disc = v(c.i)
    pv = 0.0

    for k in range(1, c.n + 1):
        u = c.m_prime + k  # date calendrier du paiement
        if u <= t:
            continue
        # délai depuis t
        s = u - t
        # survie conditionnelle à partir de x+t pendant s années
        surv_cond = table.tpx(c.x + t, s, c.birth_year)
        pv += (disc ** s) * surv_cond

    return c.A * pv


def epv_future_premiums_at_t(c: Contract, table: TGF05_Lx, t: int, P: float) -> float:
    """
    EPV à la date t (juste après prime à t) des primes futures,
    conditionnellement au fait d'être en vie à t.

    Primes payées en début d'année: dates calendrier 0..m-1.
    À la date t juste après paiement, les primes futures sont celles aux dates j > t.
    Une prime à j est à (j - t) années après t.
    """
    c.validate()
    if t < 0:
        raise ValueError("t doit être >= 0")

    disc = v(c.i)
    pv = 0.0

    for j in range(t + 1, c.m):
        s = j - t  # délai depuis t
        surv_cond = table.tpx(c.x + t, s, c.birth_year)
        pv += (disc ** s) * surv_cond

    return P * pv


def reserve(c: Contract, table: TGF05_Lx, t: int) -> float:
    """
    Réserve prospective V_t (juste après paiement de prime à t s'il y en a),
    conditionnelle à la survie à t.
    """
    c.validate()
    if t < 0:
        raise ValueError("t doit être >= 0")

    P = annual_premium(c, table)
    ben = epv_future_benefits_at_t(c, table, t)
    prem = epv_future_premiums_at_t(c, table, t, P)
    return float(ben - prem)

