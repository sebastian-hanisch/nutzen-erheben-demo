"""Die Erhebung: eine Antwort mit Rauschen, Verzerrung und Rundung, und was sie mit der Wahl macht (Formeln und Simulation).

ALLES an Fehlern in diesem Modul ist eigene Annahme dieser Demo, keine Messung an Menschen und keine gelesene Quelle:
Antwort = wahres Sicherheitsäquivalent + b + e mit der Verzerrung b (systematisch, GE) und dem Rauschen e ~ Normal(0, s^2) je Frage unabhängig.
Bei m Wiederholungen hat das Mittel die Streuung s/sqrt(m). Die Entscheidung ist monoton in der Antwort: G genau dann, wenn die Antwort über der
Schwelle CE* = CE_wahr(rho*) liegt (bei Gleichstand K); darum wird die Antwort mit der Schwelle verglichen, rho_hat dient der Anzeige.

Zähleinheit der Simulation: Erhebungslauf (eine Person, m Fragen). Zufall nur aus nue_rng (SplitMix64, Normalzahlen ohne C-Bibliothek)."""

import math
from dataclasses import dataclass

import numpy as np

import nue_rng as R
import nue_scenario as S
import nue_utility as U

MAX_DRAWS = 100_000        # Läufe mal Fragen, wenn jede Antwort einzeln gerundet wird (Obergrenze der Live-Rechnung)
ROUND_MODES = ("mittel", "jede")


def true_answer(rho0: float, X: float = 100.0) -> float:
    return U.ce_lottery(rho0, X)


def effective_threshold(cs: float, h: float) -> float:
    """Schwelle der ungerundeten Antwort, wenn auf Vielfache von h gerundet wird (.5 nach oben): a_min - h/2 mit a_min = kleinstes Vielfaches von h über cs.

    Die gerundete Antwort liegt über cs genau dann, wenn die rohe Antwort mindestens diese Schwelle hat; die Verschiebung t_eff - cs liegt in (-h/2, +h/2]."""
    if h <= 0:
        return cs
    a_min = h * (math.floor(cs / h) + 1)
    return a_min - h / 2.0


def round_half_up(a, h: float):
    """Rundung auf das nächste Vielfache von h, .5 nach oben (h = 0: keine Rundung)."""
    if h <= 0:
        return a
    return h * np.floor(np.asarray(a, dtype=float) / h + 0.5)


def flip_formula(case: S.Case, rho0: float, s: float, m: int = 1, b: float = 0.0, X: float = 100.0, h: float = 0.0, mode: str = "mittel") -> float:
    """Anteil der Erhebungsläufe, die anders wählen als die wahre Person: Phi(-|dCE|/(s/sqrt(m))) mit Verzerrung und Rundung.

    Rundung "mittel": das Mittel wird auf h gerundet (exakt: verschobene Schwelle). Rundung "jede": jede Antwort wird gerundet, dann gemittelt (Gitternäherung:
    Gitter h/m, Schwelle verschoben um höchstens h/(2m), Varianz plus h^2/12 je Antwort; eine Näherung, kein Beweis)."""
    cs = S.ce_star(case, X)
    ce0 = true_answer(rho0, X) + b
    if h > 0 and mode == "jede":
        grid = h / m
        t = effective_threshold(cs, grid)
        sd = math.sqrt((s * s + h * h / 12.0) / m)
    else:
        t = effective_threshold(cs, h)
        sd = s / math.sqrt(m)
    if sd == 0.0:
        p_g = 1.0 if (ce0 >= t if h > 0 else ce0 > t) else 0.0
    else:
        p_g = 1.0 - U.phi((t - ce0) / sd)
    return (1.0 - p_g) if rho0 > S.rho_star(case) else p_g


def gap_to_threshold(case: S.Case, rho0: float, X: float = 100.0) -> float:
    """dCE = |CE_wahr(rho0) - CE*|: Abstand der wahren Antwort zur Schwelle; bestimmt, wie oft die Wahl kippt."""
    return abs(true_answer(rho0, X) - S.ce_star(case, X))


def s_max(case: S.Case, rho0: float, X: float = 100.0, alpha: float = 0.05, m: int = 1) -> float:
    """Größtes Rauschen s, bei dem höchstens der Anteil alpha kippt: |dCE| sqrt(m) / z_(1-alpha) (ohne Verzerrung)."""
    return gap_to_threshold(case, rho0, X) * math.sqrt(m) / U.norm_ppf(1.0 - alpha)


def questions_needed(case: S.Case, rho0: float, s: float, X: float = 100.0, alpha: float = 0.05) -> float:
    """Kleinstes m mit höchstens dem Anteil alpha Kippen (ohne Verzerrung): ceil((z s/|dCE|)^2); bei rho0 = rho* unendlich."""
    d = gap_to_threshold(case, rho0, X)
    if d == 0.0:
        return math.inf
    return max(1, math.ceil((U.norm_ppf(1.0 - alpha) * s / d) ** 2))


def wrong_band(case: S.Case, X: float, h: float):
    """Band der Risikotoleranzen, die ohne jedes Rauschen allein durch die Rundung falsch gewählt werden: (untere Grenze, obere Grenze, Richtung) oder None."""
    if h <= 0:
        return None
    cs = S.ce_star(case, X)
    t = effective_threshold(cs, h)
    rs = S.rho_star(case)
    if t < cs:
        return (U.rho_hat(t, X), rs, "K gewählt als G")        # wahre Wahl K, gerundete Antwort liegt über der verschobenen Schwelle
    if t > cs:
        return (rs, U.rho_hat(t, X), "G gewählt als K")
    return None


@dataclass(frozen=True)
class Sim:
    share: float        # Anteil der Läufe mit anderer Wahl als die wahre Person
    se: float           # Standardfehler des Anteils
    runs: int           # tatsächlich gerechnete Läufe (bei Rundung jeder Antwort durch MAX_DRAWS begrenzt)
    answers: np.ndarray


def simulate_answers(ce_mean: float, s: float, m: int, runs: int, seed: int, h: float = 0.0, mode: str = "mittel") -> np.ndarray:
    """Endantworten von `runs` Erhebungsläufen (Mittel über m Fragen, ggf. gerundet). Das Mittel von m ungerundeten Antworten wird als eine
    Normalzahl der Streuung s/sqrt(m) gezogen (gleiche Verteilung); nur das Runden jeder Antwort braucht m Ziehungen je Lauf."""
    if h > 0 and mode == "jede" and m > 1:
        runs = max(1, min(runs, MAX_DRAWS // m))
        z = R.normal_array(seed, runs * m).reshape(runs, m)
        return round_half_up(ce_mean + s * z, h).mean(axis=1)
    z = R.normal_array(seed, runs)
    a = ce_mean + (s / math.sqrt(m)) * z
    return round_half_up(a, h) if h > 0 else a


def simulate(case: S.Case, rho0: float, s: float, m: int = 1, b: float = 0.0, X: float = 100.0, h: float = 0.0, mode: str = "mittel",
             runs: int = 20000, seed: int = 1) -> Sim:
    cs = S.ce_star(case, X)
    a = simulate_answers(true_answer(rho0, X) + b, s, m, runs, seed, h, mode)
    chosen_g = a > cs
    wahr_g = rho0 > S.rho_star(case)
    share = float(np.mean(chosen_g != wahr_g))
    n = len(a)
    return Sim(share, math.sqrt(max(share * (1 - share), 1e-12) / n), n, a)


def rho_hat_summary(a: np.ndarray, rho0: float, X: float = 100.0) -> dict:
    """Verteilung der Schätzung rho_hat aus Antworten: Anteil unendlich (Antwort >= X/2), Median, P10, P90 (untere Rangstatistik, damit unendliche Werte nichts verfälschen)."""
    rh = U.rho_hat(a, X)
    p10, med, p90 = np.percentile(rh, [10, 50, 90], method="lower")
    return {"inf_share": float(np.mean(a >= X / 2.0)), "median": float(med), "p10": float(p10), "p90": float(p90),
            "median_rel": float(med) / rho0, "p10_rel": float(p10) / rho0, "p90_rel": float(p90) / rho0, "rho_hat": rh}


def inf_share_formula(case: S.Case, rho0: float, s: float, m: int = 1, b: float = 0.0, X: float = 100.0) -> float:
    """Anteil der Antworten mit rho_hat = unendlich (Antwort >= X/2), geschlossen: Phi((CE0 + b - X/2)/(s/sqrt(m)))."""
    sd = s / math.sqrt(m)
    ce0 = true_answer(rho0, X) + b
    if sd == 0.0:
        return 1.0 if ce0 >= X / 2.0 else 0.0
    return U.phi((ce0 - X / 2.0) / sd)


def ratio_table(case: S.Case, ratios, s: float, m: int = 1, b: float = 0.0, X: float = 100.0, h: float = 0.0, mode: str = "mittel", alpha: float = 0.05) -> list:
    """Zeilen je Verhältnis rho0/rho*: Antwort, Abstand zur Schwelle, Kippanteil (Formel), Wertunterschied, Mehrverlust, höchstes Rauschen, Anteil unendlich."""
    rs = S.rho_star(case)
    rows = []
    for q in ratios:
        r0 = q * rs
        flip = flip_formula(case, r0, s, m, b, X, h, mode)
        gap = S.value_gap(case, r0)
        rows.append({
            "ratio": q, "rho0": r0, "answer": true_answer(r0, X), "dce": gap_to_threshold(case, r0, X), "flip": flip, "gap": gap, "loss": flip * gap,
            "s_max": s_max(case, r0, X, alpha, m) if r0 != rs else 0.0, "inf_share": inf_share_formula(case, r0, s, m, b, X),
        })
    return rows


def evpi_bridge(case: S.Case, rho0: float, a: np.ndarray, X: float = 100.0) -> dict:
    """EVPI(Sicherheitsäquivalent) in GE, gerechnet an rho_hat statt an rho0 (rho_hat unendlich gibt den Wert beim Erwartungswert)."""
    ev = S.evpi_se(case, U.rho_hat(a, X))
    wahr = float(S.evpi_se(case, rho0))
    p10, med, p90 = np.percentile(ev, [10, 50, 90])
    return {"wahr": wahr, "median": float(med), "p10": float(p10), "p90": float(p90), "mean": float(np.mean(ev)),
            "off10": float(np.mean(np.abs(ev / wahr - 1.0) > 0.10)) if wahr != 0 else float("nan")}


def sensitivity(case: S.Case, X: float) -> float:
    """g(X/rho*) = dCE/drho an der Schwelle (GE je GE): wie stark die Antwort auf die Risikotoleranz reagiert."""
    return U.g_sens(X / S.rho_star(case))


def sd_rho_hat(case: S.Case, X: float, s: float) -> float:
    """Delta-Methode SD(rho_hat) = s/g an der Schwelle: nur eine Größenordnung; sie verlangt kleines Rauschen und versagt, wenn Antworten über X/2 fallen."""
    return s / sensitivity(case, X)


def stake_table(case: S.Case, stakes, s: float, ratios=(0.9, 1.1)) -> list:
    """Einsatz X der Frage: Empfindlichkeit, SD(rho_hat), Kippanteil bei absolutem Rauschen s und bei relativem Rauschen s*X/100 (gleich bei X = 100)."""
    rs = S.rho_star(case)
    rows = []
    for X in stakes:
        s_rel = s * X / 100.0
        row = {"X": X, "g": sensitivity(case, X), "sd_abs": sd_rho_hat(case, X, s), "sd_rel": sd_rho_hat(case, X, s_rel), "s_rel": s_rel,
               "inf_abs": inf_share_formula(case, rs, s, 1, 0.0, X)}
        for q in ratios:
            row[f"abs_{q}"] = flip_formula(case, q * rs, s, 1, 0.0, X)
            row[f"rel_{q}"] = flip_formula(case, q * rs, s_rel, 1, 0.0, X)
        rows.append(row)
    return rows
