"""Der Entscheidungsfall: zwei Pläne, eine Schwelle der Risikotoleranz (ausgedachtes Zahlenbeispiel, Geldeinheiten GE).

Kapazitätsfall (eigener Code dieser Demo, nach dem Muster der Nachbar-Demos der Reihe): Plan G (groß bauen) zahlt +200 bei hoher und -100 bei niedriger Nachfrage
(je Wahrscheinlichkeit 1/2), Plan K (klein bauen oder mieten) zahlt sicher +30. Die Auszahlungen sind ausgedacht; das Beispiel ist ein Modell, kein Fall.
Der Erwartungswert von G (50) liegt über dem von K (30); G hat das größere Sicherheitsäquivalent genau dann, wenn die Risikotoleranz rho über der Schwelle
rho* liegt (CE_G(rho*) = 30). Zweiter Fall: G zahlt +200 oder -50 (Erwartungswert 75, größerer Vorsprung) und hat ein kleineres rho*."""

import functools
import math
from dataclasses import dataclass

import numpy as np

import nue_utility as U


@dataclass(frozen=True)
class Case:
    name: str
    g_payoffs: tuple
    g_probs: tuple
    k_sure: float

    @property
    def span(self) -> float:
        """Auszahlungsspanne von G in GE (hier 300 bzw. 250)."""
        return max(self.g_payoffs) - min(self.g_payoffs)

    @property
    def ev_g(self) -> float:
        return float(sum(p * x for p, x in zip(self.g_probs, self.g_payoffs)))


CASES = {
    "Kapazitätsfall": Case("Kapazitätsfall", (200.0, -100.0), (0.5, 0.5), 30.0),
    "Zweiter Fall (größerer Vorsprung)": Case("Zweiter Fall (größerer Vorsprung)", (200.0, -50.0), (0.5, 0.5), 30.0),
}
DEFAULT_CASE = "Kapazitätsfall"


def ce_g(case: Case, rho: float) -> float:
    """Sicherheitsäquivalent von G bei Risikotoleranz rho."""
    return U.ce_cara(case.g_payoffs, case.g_probs, rho)


def better_plan(case: Case, rho: float) -> str:
    """Wahre Wahl der Person mit Risikotoleranz rho: "G" genau dann, wenn CE_G(rho) > K (bei Gleichstand K)."""
    return "G" if ce_g(case, rho) > case.k_sure else "K"


@functools.lru_cache(maxsize=None)
def rho_star(case: Case) -> float:
    """Kipp-Risikotoleranz: CE_G(rho*) = K. Bisektion in log rho (CE_G wächst in rho); nur gegen eine sichere Alternative eine einzelne Zahl."""
    lo, hi = math.log(1e-3), math.log(1e9)
    if ce_g(case, math.exp(lo)) >= case.k_sure or ce_g(case, math.exp(hi)) <= case.k_sure:
        raise ValueError("kein Vorzeichenwechsel von CE_G - K: G und K haben für keine Risikotoleranz einen Gleichstand")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ce_g(case, math.exp(mid)) < case.k_sure:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


@functools.lru_cache(maxsize=None)
def ce_star(case: Case, X: float = 100.0) -> float:
    """Schwelle der Antwort: G genau dann, wenn die Antwort auf die Lotterie 0 oder X über CE_wahr(rho*) liegt (Entscheidung monoton in der Antwort)."""
    return U.ce_lottery(rho_star(case), X)


def value_gap(case: Case, rho: float) -> float:
    """Wertunterschied |CE_G - CE_K| der beiden Pläne für die Person: bestimmt den Verlust beim Kippen (nicht zu verwechseln mit dem Abstand der Antwort zur Schwelle)."""
    return abs(ce_g(case, rho) - case.k_sure)


def evpi_se(case: Case, rho):
    """Zahlungsbereitschaft für vollkommene Information (Sicherheitsäquivalent) in GE: CE(beste Wahl je Zustand) - max(CE_G, K); rho = inf: Erwartungswert.

    Zahl oder Feld. Der Wert steht in GE; als Anteil hätte er einen Nenner, der immer daneben stehen müsste (hier nicht benutzt)."""
    r = np.asarray(rho, dtype=float)
    scalar = r.ndim == 0
    r1 = np.atleast_1d(r)
    best = np.asarray([max(x, case.k_sure) for x in case.g_payoffs])
    p = np.asarray(case.g_probs, dtype=float)
    finite = np.isfinite(r1)
    rf = np.maximum(np.where(finite, r1, 1.0), 1e-9)
    ce_perf = _ce_vec(best, p, rf)
    ce_g_vec = _ce_vec(np.asarray(case.g_payoffs), p, rf)
    out = ce_perf - np.maximum(ce_g_vec, case.k_sure)
    out = np.where(finite, out, float(np.sum(p * best)) - max(case.ev_g, case.k_sure))
    return float(out[0]) if scalar else out


def _ce_vec(x: np.ndarray, p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Sicherheitsäquivalent für ein Feld von Risikotoleranzen (Logsumexp über die Zustände)."""
    t = -x[None, :] / r[:, None]
    m = t.max(axis=1)
    return -r * (m + np.log(np.sum(p[None, :] * np.exp(t - m[:, None]), axis=1)))
