"""Druckt die Zahlen der README (Messreihe dieser Demo, eigener Zufallsstrom SplitMix64) mit ihren Voraussetzungen; tests/test_claims.py prüft sie als Band.

Aufruf (aus dem Repo-Ordner, Python des Test-venv):  python tools/nue_messungen.py
Formelwerte sind exakt reproduzierbar (Toleranz 1e-9); Simulationszählungen kommen aus dem Zufallsstrom `nue_rng` mit festem Zufalls-Seed und gelten als Band
(4 Standardfehler). Nichts davon ist an Menschen gemessen: Rauschen, Verzerrung und Rundung sind Annahmen des Modells."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import nue_constants as C  # noqa: E402
import nue_elicit as E  # noqa: E402
import nue_scenario as S  # noqa: E402
import nue_utility as U  # noqa: E402

CASE = S.CASES["Kapazitätsfall"]
CASE2 = S.CASES["Zweiter Fall (größerer Vorsprung)"]
RS = S.rho_star(CASE)
CS = S.ce_star(CASE, 100.0)
SEED = 4711


def abschnitt(t):
    print(f"\n=== {t}")


def main():
    abschnitt("A. Schwelle (Kapazitätsfall, X = 100)")
    print(f"rho* = {RS:.6f} GE, CE* = {CS:.6f} GE, g(100/rho*) = {U.g_sens(100 / RS):.5f}, rho* Zweiter Fall = {S.rho_star(CASE2):.4f} GE")
    print(f"EVPI(SÄ): rho 20 = {S.evpi_se(CASE, 20.0):.3f}, rho* = {S.evpi_se(CASE, RS):.3f}, inf = {S.evpi_se(CASE, math.inf):.1f}")

    abschnitt("B. Kippanteil (Formel), s = 2 GE, m = 1")
    for r in E.ratio_table(CASE, C.RATIOS, 2.0, 1):
        print(f"  {r['ratio']:4.2f} rho*: Antwort {r['answer']:.3f}, dCE {r['dce']:.4f}, Kippen {100 * r['flip']:.2f} %, Wertunterschied {r['gap']:.2f}, Mehrverlust {r['loss']:.3f}, "
              f"s_max(5 %) {r['s_max']:.3f}, Anteil rho_hat unendlich {100 * r['inf_share']:.1f} %")
    print(f"  m = 4 bei 0,9 rho*: {100 * E.flip_formula(CASE, 0.9 * RS, 2.0, 4):.2f} %")
    print(f"  Fragen für höchstens 5 %: 0,9 rho* {E.questions_needed(CASE, 0.9 * RS, 2.0)}, 1,1 rho* {E.questions_needed(CASE, 1.1 * RS, 2.0)}; Person ρ0 = 500: {E.questions_needed(CASE, 500.0, 2.0)}")
    print(f"  Person rho0 = 500 GE: wahre Antwort {U.ce_lottery(500.0):.4f}, dCE {E.gap_to_threshold(CASE, 500.0):.4f}, Kippen {100 * E.flip_formula(CASE, 500.0, 2.0):.2f} %")

    abschnitt(f"B2. Simulation im eigenen Strom (Zufalls-Seed {SEED}, 40000 Läufe), s = 2 GE, m = 1")
    for i, q in enumerate(C.RATIOS):
        sim = E.simulate(CASE, q * RS, 2.0, 1, runs=40000, seed=SEED + i)
        f = E.flip_formula(CASE, q * RS, 2.0, 1)
        print(f"  {q:4.2f} rho*: simuliert {100 * sim.share:.2f} % (SE {100 * sim.se:.2f}), Formel {100 * f:.2f} %, Abweichung {abs(sim.share - f) / sim.se:.2f} SE")

    abschnitt("C. Schätzung rho_hat bei rho0 = rho*, 40000 Läufe")
    for s, q in ((2.0, 1.0), (5.0, 1.0), (5.0, 4.0)):
        sim = E.simulate(CASE, q * RS, s, 1, runs=40000, seed=SEED + 50)
        summ = E.rho_hat_summary(sim.answers, q * RS)
        print(f"  s = {s:.0f}, {q:.0f} rho*: Anteil unendlich Formel {100 * E.inf_share_formula(CASE, q * RS, s):.2f} %, simuliert {100 * summ['inf_share']:.2f} %, "
              f"Median/rho0 {summ['median_rel']:.3f}, P10 {summ['p10_rel']:.3f}, P90 {summ['p90_rel']}")
    print(f"  SD(rho_hat) Delta-Methode X = 100: {E.sd_rho_hat(CASE, 100.0, 2.0):.1f} GE = {E.sd_rho_hat(CASE, 100.0, 2.0) / RS:.3f} rho*")

    abschnitt("D. Einsatz (s = 2 GE absolut, 2 % von X relativ; Formel)")
    for r in E.stake_table(CASE, C.X_OPTIONS, 2.0):
        print(f"  X = {r['X']:4d}: g {r['g']:.5f}, SD abs {r['sd_abs']:.1f}, SD rel {r['sd_rel']:.1f}, Kippen abs 0,9/1,1 {100 * r['abs_0.9']:.1f}/{100 * r['abs_1.1']:.1f} %, "
              f"rel {100 * r['rel_0.9']:.1f}/{100 * r['rel_1.1']:.1f} %, Anteil unendlich abs {100 * r['inf_abs']:.1f} %")

    abschnitt("E. Verzerrung b (Formel), 0,9 rho*, s = 2")
    for b in (0.0, 0.5):
        print(f"  b = {b}: " + ", ".join(f"m={m}: {100 * E.flip_formula(CASE, 0.9 * RS, 2.0, m, b):.1f} %" for m in (1, 4, 16, 100, 1000)))
    for q in C.RATIOS:
        d = E.gap_to_threshold(CASE, q * RS)
        print(f"  Verzerrungsgrenze {q:4.2f} rho*: {d:.4f} GE = {100 * d / U.ce_lottery(q * RS):.2f} % der Antwort")

    abschnitt("F. Rundung")
    for h in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0):
        band = E.wrong_band(CASE, 100.0, h)
        print(f"  h = {h}: Verschiebung {E.effective_threshold(CS, h) - CS:+.4f}, Band {band}")
    print(f"  ρ0 = 520: wahre Antwort {U.ce_lottery(520.0):.4f}; gerundet h = 0,5/1/5: {[float(E.round_half_up(U.ce_lottery(520.0), h)) for h in (0.5, 1.0, 5.0)]}")
    for h, s, m in ((5.0, 2.0, 16), (5.0, 5.0, 16), (5.0, 5.0, 100), (1.0, 2.0, 16)):
        print(f"  Gitternäherung h = {h}, s = {s}, m = {m}, 0,9 rho*: {100 * E.flip_formula(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, 'jede'):.2f} % "
              f"(ungerundet {100 * E.flip_formula(CASE, 0.9 * RS, s, m):.2f} %; Mittel gerundet {100 * E.flip_formula(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, 'mittel'):.2f} %)")

    abschnitt("G. EVPI(SÄ) an rho_hat, s = 2, m = 1, 60000 Läufe")
    for q in (0.1, 0.5, 1.0, 2.0):
        sim = E.simulate(CASE, q * RS, 2.0, 1, runs=60000, seed=SEED + 90)
        b = E.evpi_bridge(CASE, q * RS, sim.answers)
        print(f"  {q} rho*: wahr {b['wahr']:.2f}, Median {b['median']:.2f}, P10 {b['p10']:.2f}, P90 {b['p90']:.2f}, Mittel {b['mean']:.2f}, Abweichung > 10 % in {100 * b['off10']:.1f} %")


if __name__ == "__main__":
    main()
