"""Mini-Instanzen von Hand (Brüche, Taschenrechnerwerte) für den Kern: Sicherheitsäquivalent, Umkehrung, Schwelle, Empfindlichkeit."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import nue_elicit as E
import nue_scenario as S
import nue_utility as U


def test_hand_example_fractions_are_exact():
    """Person mit r = e^(-25/rho) = 1/2, Nutzen auf 0 bis 100 normiert: u(25) = 8/15, u(50) = 4/5, u(75) = 14/15 (von Hand: (1 - r^k)/(1 - r^4) mit 1 - 1/16 = 15/16)."""
    h = U.hand_example()
    assert (h["u25"], h["u50"], h["u75"]) == (Fr(8, 15), Fr(4, 5), Fr(14, 15))
    assert h["ce_exponent"] == Fr(17, 32)                       # E u(Lotterie 0 oder 100) = 1/2 gibt r^(CE/25) = 1 - (15/16)/2 = 17/32
    assert h["u50"] == 1 / (1 + Fr(1, 2) ** 2)                  # u(50) = 1/(1 + r^2)
    assert h["rho_25"] == pytest.approx(25 / math.log(2), abs=1e-12)
    assert h["ce"] == pytest.approx(25 * math.log2(32 / 17), abs=1e-12) and h["ce"] == pytest.approx(22.8134, abs=1e-4)


def test_hand_example_two_answers_contradict_by_26_percent():
    """p50 = 3/4 statt 4/5 gibt r^2 = 1/3, rho = 50/ln 3 = 45,51 GE gegen 36,07 GE aus p25: 26 % Unterschied."""
    h = U.hand_example()
    assert h["rho_50_widerspruch"] == pytest.approx(45.5120, abs=1e-3)
    assert h["rho_25"] == pytest.approx(36.0674, abs=1e-3)
    assert h["widerspruch_prozent"] == pytest.approx(26.19, abs=0.01)
    assert U.rho_from_p(0.75, 100.0) == pytest.approx(h["rho_50_widerspruch"], abs=1e-12)


def test_probability_equivalent_round_trip_and_hand_value():
    rho = 25 / math.log(2)
    assert U.p_answer(rho, 100.0) == pytest.approx(0.8, abs=1e-12)          # u(50) = 4/5
    for r in (10.0, 50.0, 500.0, 5000.0):
        assert U.rho_from_p(U.p_answer(r, 100.0), 100.0) == pytest.approx(r, rel=1e-9)
    assert U.rho_from_p(0.5, 100.0) == math.inf and U.p_answer(math.inf, 100.0) == 0.5


def test_certainty_equivalent_hand_values():
    """Lotterie 0 oder 100, rho = 100: CE = -100 ln((1 + e^-1)/2) = 37,988549304 (Taschenrechner, V2 A1)."""
    assert U.ce_lottery(100.0, 100.0) == pytest.approx(37.988549304, abs=1e-8)
    assert U.ce_lottery(math.inf, 100.0) == 50.0
    assert U.ce_lottery(np.array([100.0, 100.0]), 100.0).shape == (2,)


def test_capacity_case_hand_values(case):
    """Erwartungswerte G = 50, K = 30; rho* = 555,801431 GE, CE* = 47,754022 GE (50-stellige Bisektion der früheren Messung); Person bei 500 GE wählt K."""
    assert case.ev_g == 50.0 and case.k_sure == 30.0 and case.span == 300.0
    assert S.rho_star(case) == pytest.approx(555.801431, abs=1e-5)
    assert S.ce_star(case, 100.0) == pytest.approx(47.754022, abs=1e-5)
    assert S.ce_g(case, 500.0) == pytest.approx(27.83, abs=0.01) and S.better_plan(case, 500.0) == "K"
    assert S.better_plan(case, 600.0) == "G"


def test_second_case_threshold(case2):
    assert case2.ev_g == 75.0
    assert S.rho_star(case2) == pytest.approx(158.055, abs=1e-3)


def test_threshold_exists_only_with_a_sign_change():
    dominiert = S.Case("x", (10.0, 5.0), (0.5, 0.5), 3.0)       # G ist für jede Risikotoleranz besser als K
    with pytest.raises(ValueError):
        S.rho_star(dominiert)


def test_sensitivity_closed_form_at_z_ln3():
    """z = ln 3: e^-z = 1/3, f = ln(3/2), 1/(1 + e^z) = 1/4, also g = ln(3/2) - (ln 3)/4 = 0,130812."""
    assert U.g_sens(math.log(3)) == pytest.approx(math.log(1.5) - math.log(3) / 4, abs=1e-12)
    assert U.g_sens(math.log(3)) == pytest.approx(0.130812, abs=1e-6)


def test_sensitivity_at_threshold(case):
    rs = S.rho_star(case)
    assert U.g_sens(100 / rs) == pytest.approx(0.00403, abs=5e-6)
    assert U.g_sens(800 / rs) == pytest.approx(0.20455, abs=5e-5)
    assert E.sd_rho_hat(case, 100.0, 2.0) == pytest.approx(496.3, abs=0.5)


def test_inverse_special_values():
    assert U.rho_hat(50.0, 100.0) == math.inf and U.rho_hat(60.0, 100.0) == math.inf
    assert U.rho_hat(0.0, 100.0) == 0.0 and U.rho_hat(-3.0, 100.0) == 0.0
    out = U.rho_hat(np.array([0.0, 47.0, 50.0, -1.0]), 100.0)
    assert out[0] == 0.0 and np.isfinite(out[1]) and out[2] == math.inf and out[3] == 0.0
    assert U.ce_lottery(U.rho_hat(30.0, 100.0), 100.0) == pytest.approx(30.0, abs=1e-9)


def test_normal_quantile_values():
    assert U.norm_ppf(0.95) == pytest.approx(1.6448536269514722, abs=1e-12)
    assert U.norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert U.phi(0.0) == 0.5 and U.phi(1.959963984540054) == pytest.approx(0.975, abs=1e-12)
    with pytest.raises(ValueError):
        U.norm_ppf(1.0)


def test_effective_threshold_hand_cases(case):
    """CE* = 47,754: h = 1 gibt a_min = 48, Schwelle 47,5 (Verschiebung -0,254); h = 5 gibt a_min = 50, Schwelle 47,5; h = 0,5 gibt a_min = 48, Schwelle 47,75."""
    cs = S.ce_star(case, 100.0)
    assert E.effective_threshold(cs, 1.0) == 47.5
    assert E.effective_threshold(cs, 5.0) == 47.5
    assert E.effective_threshold(cs, 0.5) == 47.75
    assert E.effective_threshold(cs, 0.0) == cs
    assert list(E.round_half_up(np.array([47.5, 47.49, 48.5, 0.25]), 1.0)) == [48.0, 47.0, 49.0, 0.0]
