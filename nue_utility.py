"""Exponentialnutzen, Sicherheitsäquivalent, Umkehrung und Schwelle (Kern der Demo, nur Standardbibliothek und numpy).

Konvention: u(x) = 1 - exp(-x/rho) auf dem Zuwachs x in Geldeinheiten (GE); rho ist die Risikotoleranz in GE (die Nachbar-Demo kuchen-vergroessern-demo
schreibt gamma = 1/rho je Euro). Sicherheitsäquivalent CE = -rho ln E[exp(-x/rho)]; für die Erhebungslotterie "0 oder X mit je 1/2"
CE_wahr(rho) = -rho ln((1 + exp(-X/rho))/2), wachsend in rho, Grenzwerte 0 (rho gegen 0) und X/2 (rho gegen unendlich).

Numerik: ln((1 + e^-z)/2) wird als log1p(expm1(-z)/2) gerechnet (bei z = X/rho nahe 0 löscht die naive Form Stellen aus); Summen von Exponentialtermen
laufen über eine Logsumexp-Form. Die Umkehrung rho_hat(a) ist eine vektorisierte Bisektion in log rho (keine Bibliothek)."""

import math
from fractions import Fraction

import numpy as np

INF = math.inf
_FLOOR = 1e-9      # Untergrenze der Risikotoleranz in der Umkehrung (Bruchteil von X)
_CEIL = 1e15       # Obergrenze (Vielfaches von X); darüber lässt sich a = X/2 - X^2/(8 rho) in double nicht mehr von X/2 unterscheiden


def phi(z):
    """Verteilungsfunktion der Standardnormalverteilung."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_ppf(p: float) -> float:
    """Quantil der Standardnormalverteilung (Bisektion auf phi; 0 < p < 1)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p muss in (0, 1) liegen")
    lo, hi = -12.0, 12.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ce_lottery(rho, X: float = 100.0):
    """Wahre Antwort: Sicherheitsäquivalent der Lotterie 0 oder X (je 1/2) bei Risikotoleranz rho (Zahl oder Feld; rho = inf gibt X/2)."""
    r = np.asarray(rho, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        z = X / r
        out = -r * np.log1p(np.expm1(-z) / 2.0)
    out = np.where(np.isinf(r), X / 2.0, out)
    return float(out) if out.ndim == 0 else out


def ce_cara(payoffs, probs, rho: float) -> float:
    """Sicherheitsäquivalent einer diskreten Lotterie bei Exponentialnutzen (Logsumexp-Form); rho = inf gibt den Erwartungswert."""
    x = np.asarray(payoffs, dtype=float)
    p = np.asarray(probs, dtype=float)
    if math.isinf(rho):
        return float(np.sum(p * x))
    t = -x / rho
    m = float(np.max(t))
    return float(-rho * (m + math.log(float(np.sum(p * np.exp(t - m))))))


def g_sens(z):
    """Empfindlichkeit g(z) = dCE/drho = f(z) - z/(1 + e^z) mit f(z) = -ln((1 + e^-z)/2) und z = X/rho; wachsend in z, Grenzwert ln 2."""
    z = np.asarray(z, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        f = -np.log1p(np.expm1(-z) / 2.0)
        tail = np.where(z > 700.0, 0.0, z / (1.0 + np.exp(np.minimum(z, 700.0))))
    out = f - tail
    return float(out) if out.ndim == 0 else out


def rho_hat(a, X: float = 100.0):
    """Schätzung der Risikotoleranz aus der Antwort a (Umkehrung von ce_lottery): a >= X/2 gibt unendlich (risikoneutral gelesen), a <= 0 gibt 0.

    Zahl oder Feld; vektorisierte Bisektion in log rho über [1e-9 X, 1e15 X]."""
    arr = np.asarray(a, dtype=float)
    scalar = arr.ndim == 0
    a1 = np.atleast_1d(arr)
    lo = np.full(a1.shape, math.log(_FLOOR * X))
    hi = np.full(a1.shape, math.log(_CEIL * X))
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = ce_lottery(np.exp(mid), X) < a1       # Antwort liegt über CE_wahr(mid): rho muss größer sein
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out = np.exp(0.5 * (lo + hi))
    out = np.where(a1 >= X / 2.0, INF, out)
    out = np.where(a1 <= 0.0, 0.0, out)
    return float(out[0]) if scalar else out


def p_answer(rho: float, X: float = 100.0) -> float:
    """Wahrscheinlichkeitsäquivalent: Antwort p auf "sicher X/2 ~ Lotterie (X mit p, sonst 0)"; u normiert auf [0, X]: p = 1/(1 + exp(-X/(2 rho)))."""
    if math.isinf(rho):
        return 0.5
    return 1.0 / (1.0 + math.exp(-X / (2.0 * rho)))


def rho_from_p(p: float, X: float = 100.0) -> float:
    """Umkehrung des Wahrscheinlichkeitsäquivalents: rho = (X/2) / ln(p/(1 - p)); p <= 1/2 gibt unendlich (risikoneutral gelesen)."""
    if p <= 0.5:
        return INF
    if p >= 1.0:
        return 0.0
    return (X / 2.0) / math.log(p / (1.0 - p))


def hand_example() -> dict:
    """Handbeispiel in exakten Brüchen: Person mit r = exp(-25/rho) = 1/2 (rho = 25/ln 2), Nutzen auf 0 bis 100 normiert, u(x) = (1 - r^(x/25))/(1 - r^4)."""
    r = Fraction(1, 2)

    def u(k: int) -> Fraction:
        return (1 - r ** k) / (1 - r ** 4)

    p25 = u(1)
    p50 = u(2)
    p75 = u(3)
    # Eine zweite Antwort p50 = 3/4 statt 4/5: r^2 = 1/p - 1 = 1/3, rho = 50/ln 3 gegen rho = 25/ln 2 aus der ersten Frage
    rho_25 = 25.0 / math.log(2.0)
    rho_50_widerspruch = 50.0 / math.log(3.0)
    return {
        "r": r, "u25": p25, "u50": p50, "u75": p75,
        "ce_exponent": 1 - (1 - r ** 4) / 2,          # r^(CE/25) = 17/32
        "ce": 25.0 * math.log2(32.0 / 17.0),
        "rho_25": rho_25, "rho_50_widerspruch": rho_50_widerspruch,
        "widerspruch_prozent": 100.0 * (rho_50_widerspruch / rho_25 - 1.0),
    }


def utility_curve(x, rho: float, X: float):
    """Nutzen u(x) = (1 - e^(-x/rho))/(1 - e^(-X/rho)) auf 0 bis 1 normiert (rho = inf: linear)."""
    x = np.asarray(x, dtype=float)
    if math.isinf(rho) or rho <= 0:
        return x / X if math.isinf(rho) else np.where(x > 0, 1.0, 0.0)
    return np.expm1(-x / rho) / np.expm1(-X / rho)
