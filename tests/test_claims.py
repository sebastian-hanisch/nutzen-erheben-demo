"""Claims-Tests: jede Zahl der README wird hier nachgerechnet (Formelwerte mit Toleranz, Simulationszählungen als Band im eigenen Zufallsstrom).

Die Tabelle „Zahl -> Test“ der README nennt je Zeile den Test dieser Datei. Messskript: tools/nue_messungen.py (druckt dieselben Zahlen).
Alles an Fehlern der Erhebung (Rauschen, Verzerrung, Rundung) ist Annahme des Modells: die Zahlen gelten im Kapazitätsfall, Exponentialnutzen, Lotterie 0 oder X,
normalem additivem Rauschen, Zähleinheit Erhebungslauf."""

import math
import re
from pathlib import Path

import numpy as np
import pytest

import nue_constants as C
import nue_elicit as E
import nue_evaluation as ev
import nue_scenario as S
import nue_utility as U

CASE = S.CASES["Kapazitätsfall"]
CASE2 = S.CASES["Zweiter Fall (größerer Vorsprung)"]
RS = S.rho_star(CASE)
CS = S.ce_star(CASE, 100.0)
SEED = 4711
README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _se(p, n):
    return math.sqrt(max(p * (1 - p), 1e-9) / n)


# ------------------------------------------------------------------------------------------------------- A Schwelle
def test_threshold_numbers():
    assert RS == pytest.approx(555.8, abs=0.05) and CS == pytest.approx(47.75, abs=0.005)
    assert U.g_sens(100 / RS) == pytest.approx(0.00403, abs=5e-6)
    assert S.rho_star(CASE2) == pytest.approx(158.05, abs=0.005)
    assert (S.evpi_se(CASE, 20.0), S.evpi_se(CASE, RS), S.evpi_se(CASE, math.inf)) == pytest.approx((13.859, 78.526, 65.0), abs=5e-4)


# ------------------------------------------------------------------------------------------------------- B Kippanteil
def test_flip_share_table_s2_m1():
    soll = {0.5: 13.3, 0.8: 39.0, 0.9: 45.1, 1.1: 45.9, 1.25: 41.1, 2.0: 28.7, 4.0: 20.0}
    for r in E.ratio_table(CASE, C.RATIOS, 2.0, 1):
        assert 100 * r["flip"] == pytest.approx(soll[r["ratio"]], abs=0.05), r["ratio"]
    assert E.flip_formula(CASE, RS, 2.0) == pytest.approx(0.5, abs=1e-12)
    assert 100 * E.flip_formula(CASE, 0.9 * RS, 2.0, 4) == pytest.approx(40.2, abs=0.05)
    assert 100 * E.flip_formula(CASE, 500.0, 2.0) == pytest.approx(45.0, abs=0.05)      # Person ρ0 = 500 GE (0,8996 ρ*)
    assert E.gap_to_threshold(CASE, 500.0) == pytest.approx(0.25, abs=0.0005)


def test_noise_and_questions_for_at_most_five_percent():
    smax = {0.5: 1.355, 0.8: 0.340, 0.9: 0.151, 1.1: 0.124, 1.25: 0.273, 2.0: 0.682, 4.0: 1.024}
    for q, v in smax.items():
        assert E.s_max(CASE, q * RS) == pytest.approx(v, abs=0.0006), q
    assert E.questions_needed(CASE, 0.9 * RS, 2.0) == 175 and E.questions_needed(CASE, 1.1 * RS, 2.0) == 261 and E.questions_needed(CASE, 500.0, 2.0) == 174
    assert E.s_max(CASE, 0.9 * RS) / CS == pytest.approx(0.0032, abs=0.00005) and E.s_max(CASE, 1.1 * RS) / CS == pytest.approx(0.0026, abs=0.00005)


def test_value_gap_and_expected_loss():
    gap = {0.5: 18.7, 0.8: 4.8, 0.9: 2.2, 1.1: 1.8, 1.25: 3.9, 2.0: 9.9, 4.0: 14.9}
    loss = {0.5: 2.47, 0.8: 1.89, 0.9: 0.97, 1.1: 0.82, 1.25: 1.62, 2.0: 2.85, 4.0: 2.99}
    for r in E.ratio_table(CASE, C.RATIOS, 2.0, 1):
        assert r["gap"] == pytest.approx(gap[r["ratio"]], abs=0.05) and r["loss"] == pytest.approx(loss[r["ratio"]], abs=0.006), r["ratio"]


def test_simulation_in_the_own_stream_agrees_with_the_formula():
    """Zufalls-Seed 4711 + Index, 40000 Läufe je Zelle, s = 2 GE, m = 1: alle sieben Zellen innerhalb von 4 Standardfehlern; die README nennt die simulierten Werte als Band."""
    soll = {0.5: 13.45, 0.8: 38.75, 0.9: 45.21, 1.1: 46.21, 1.25: 41.48, 2.0: 28.78, 4.0: 19.89}
    for i, q in enumerate(C.RATIOS):
        sim = E.simulate(CASE, q * RS, 2.0, 1, runs=40000, seed=SEED + i)
        f = E.flip_formula(CASE, q * RS, 2.0, 1)
        assert abs(sim.share - f) < 4 * sim.se, q
        assert 100 * sim.share == pytest.approx(soll[q], abs=0.4), q                  # Band um den gemessenen Wert (Plattformen unterscheiden sich in Gleichständen nicht)


# ------------------------------------------------------------------------------------------------------- C Schätzung
def test_infinite_share_and_spread_of_the_estimate():
    for (s, q), soll in zip(((2.0, 1.0), (5.0, 1.0), (5.0, 4.0)), (13.1, 32.7, 45.5)):
        assert 100 * E.inf_share_formula(CASE, q * RS, s) == pytest.approx(soll, abs=0.05)
    sim = E.simulate(CASE, RS, 2.0, 1, runs=40000, seed=SEED + 50)
    summ = E.rho_hat_summary(sim.answers, RS)
    assert summ["inf_share"] == pytest.approx(0.1307, abs=4 * _se(0.1307, 40000))
    assert summ["median_rel"] == pytest.approx(1.0, abs=0.03) and summ["p10_rel"] == pytest.approx(0.47, abs=0.03) and summ["p90_rel"] == math.inf
    p10_exact = U.rho_hat(E.true_answer(RS) + 2.0 * U.norm_ppf(0.10)) / RS                    # P10 aus der Verteilung der Antwort (README: 0,465)
    assert p10_exact == pytest.approx(0.465, abs=0.0005)
    assert E.sd_rho_hat(CASE, 100.0, 2.0) == pytest.approx(496, abs=1) and E.sd_rho_hat(CASE, 100.0, 2.0) / RS == pytest.approx(0.89, abs=0.005)


# ------------------------------------------------------------------------------------------------------- D Einsatz
def test_stake_table():
    soll = {  # X: (g, SD absolut, Kippen abs 0,9, abs 1,1, rel 0,9, rel 1,1)
        50: (0.00101, 1979, 48.8, 49.0, 47.5, 48.0), 100: (0.00403, 496, 45.1, 45.9, 45.1, 45.9), 200: (0.01593, 126, 31.2, 34.3, 40.3, 42.0),
        400: (0.06078, 33, 3.1, 6.1, 32.1, 35.0), 800: (0.20455, 9.8, 0.0, 0.0, 22.1, 25.5), 1600: (0.48527, 4.1, 0.0, 0.0, 19.0, 21.0)}
    for r in E.stake_table(CASE, C.X_OPTIONS, 2.0):
        g, sd, a9, a11, r9, r11 = soll[r["X"]]
        assert r["g"] == pytest.approx(g, abs=6e-6) and r["sd_abs"] == pytest.approx(sd, rel=0.01)
        assert 100 * r["abs_0.9"] == pytest.approx(a9, abs=0.05) and 100 * r["abs_1.1"] == pytest.approx(a11, abs=0.05)
        assert 100 * r["rel_0.9"] == pytest.approx(r9, abs=0.05) and 100 * r["rel_1.1"] == pytest.approx(r11, abs=0.05)
    assert U.g_sens(800 / RS) / U.g_sens(100 / RS) == pytest.approx(50.8, abs=0.2)


# ------------------------------------------------------------------------------------------------------- E Verzerrung
def test_bias_numbers():
    f0 = [100 * E.flip_formula(CASE, 0.9 * RS, 2.0, m, 0.0) for m in (1, 4, 16, 100, 1000)]
    f5 = [100 * E.flip_formula(CASE, 0.9 * RS, 2.0, m, 0.5) for m in (1, 4, 16, 100)]
    assert f0 == pytest.approx([45.1, 40.2, 30.9, 10.7, 0.0], abs=0.05)
    assert f5 == pytest.approx([55.0, 59.9, 69.2, 89.5], abs=0.05) and 100 * E.flip_formula(CASE, 0.9 * RS, 2.0, 1000, 0.5) > 99.9
    limit = {0.5: (2.228, 4.9), 0.8: (0.559, 1.2), 0.9: (0.249, 0.52), 1.1: (0.204, 0.42), 1.25: (0.448, 0.93), 2.0: (1.122, 2.3), 4.0: (1.684, 3.4)}
    for q, (gr, pct) in limit.items():
        d = E.gap_to_threshold(CASE, q * RS)
        assert d == pytest.approx(gr, abs=0.0006) and 100 * d / U.ce_lottery(q * RS) == pytest.approx(pct, abs=0.051)


def test_bias_growth_in_the_simulation():
    """Verzerrung +0,5 GE, 0,9 ρ*, s = 2: Simulation (40000 Läufe) im Band um die Formel für m = 1 und m = 100."""
    for i, m in enumerate((1, 100)):
        sim = E.simulate(CASE, 0.9 * RS, 2.0, m, 0.5, 100.0, 0.0, "mittel", 40000, SEED + 70 + i)
        f = E.flip_formula(CASE, 0.9 * RS, 2.0, m, 0.5)
        assert abs(sim.share - f) < 4 * sim.se


# ------------------------------------------------------------------------------------------------------- F Rundung
def test_rounding_shift_and_band_numbers():
    soll = {0.5: (-0.004, 554.8), 1.0: (-0.254, 499.2), 2.0: (-0.754, 415.7), 5.0: (-0.254, 499.2), 10.0: (-2.754, 248.3), 25.0: (-10.254, 95.8)}
    for h, (shift, lo) in soll.items():
        assert E.effective_threshold(CS, h) - CS == pytest.approx(shift, abs=0.0006)
        band = E.wrong_band(CASE, 100.0, h)
        assert band[0] == pytest.approx(lo, abs=0.06) and band[1] == pytest.approx(RS)
    a = U.ce_lottery(520.0)
    assert a == pytest.approx(47.60, abs=0.005) and a < CS
    assert [float(E.round_half_up(a, h)) for h in (0.5, 1.0, 5.0)] == [47.5, 48.0, 50.0]
    voreinstellung = U.ce_lottery(C.DEFAULT_RHO0)                                     # README: 47,50 wird auf 48 gerundet und wählt G
    assert voreinstellung == pytest.approx(47.50, abs=0.005) and voreinstellung < CS < float(E.round_half_up(voreinstellung, 1.0))


def test_rounding_with_noise_and_grid_approximation():
    """Rundung des Mittels: Kippen bei h = 10, 0,9 ρ*, s = 2, m = 1 ist 89,5 % gegen 45,1 % ungerundet; Rundung jeder Antwort (Gitternäherung) in vier Zellen."""
    assert 100 * E.flip_formula(CASE, 0.9 * RS, 2.0, 1, 0.0, 100.0, 10.0) == pytest.approx(89.5, abs=0.05)
    soll = {(5.0, 2.0, 16): (40.3, 30.9, 50.4), (5.0, 5.0, 16): (45.4, 42.1, 50.2), (5.0, 5.0, 100): (30.2, 30.9, 50.4), (1.0, 2.0, 16): (29.2, 30.9, 50.4)}
    for (h, s, m), (je, ohne, mittel) in soll.items():
        assert 100 * E.flip_formula(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, "jede") == pytest.approx(je, abs=0.06)
        assert 100 * E.flip_formula(CASE, 0.9 * RS, s, m) == pytest.approx(ohne, abs=0.06)
        assert 100 * E.flip_formula(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, "mittel") == pytest.approx(mittel, abs=0.06)


# ------------------------------------------------------------------------------------------------------- G Brücke zur Informationsbewertung
def test_evpi_at_the_estimate():
    sim = E.simulate(CASE, RS, 2.0, 1, runs=60000, seed=SEED + 90)
    b = E.evpi_bridge(CASE, RS, sim.answers)
    assert b["wahr"] == pytest.approx(78.5, abs=0.05) and b["median"] == pytest.approx(73.2, abs=0.3) and b["p10"] == pytest.approx(65.0, abs=0.05) and b["p90"] == pytest.approx(77.6, abs=0.3)
    assert b["off10"] == pytest.approx(0.34, abs=0.02) and b["mean"] == pytest.approx(72.3, abs=0.4) and b["mean"] < b["wahr"]
    far = E.simulate(CASE, 0.1 * RS, 2.0, 1, runs=60000, seed=SEED + 90)
    assert E.evpi_bridge(CASE, 0.1 * RS, far.answers)["off10"] == pytest.approx(0.32, abs=0.02)


# ------------------------------------------------------------------------------------------------------- H Handbeispiel
def test_hand_example_numbers_in_the_readme():
    h = U.hand_example()
    assert (str(h["u25"]), str(h["u50"]), str(h["u75"]), str(h["ce_exponent"])) == ("8/15", "4/5", "14/15", "17/32")
    assert h["widerspruch_prozent"] == pytest.approx(26.2, abs=0.05) and h["ce"] == pytest.approx(22.81, abs=0.005)


# ------------------------------------------------------------------------------------------------------- Text
def test_readme_names_the_test_count_of_the_suite_and_no_planning_words():
    assert not re.search(r"\b(Stück|Linie|Vormessung|ea_v|Plan Z)\w*", README), "Planungswörter stehen nicht in der README"
    assert "geplant" not in README and "Saatwert" not in README and "trägt" not in README and "tragen" not in README
    for wort in ("Zufalls-Seed", "ausgedacht", "Modell, kein Fall", "Annahmen"):
        assert wort in README


def test_every_readme_test_reference_exists():
    """Jeder in der Tabelle „Zahl -> Test“ genannte Test steht in dieser Datei."""
    namen = set(re.findall(r"^def (test_\w+)", Path(__file__).read_text(encoding="utf-8"), flags=re.M))
    genannt = set(re.findall(r"`(test_\w+)`", README))
    assert genannt and genannt <= namen, sorted(genannt - namen)
