"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen: kein Rauschen, ein Gleichstand, Extremwerte von rho, a <= 0, Rundung über X/2, Grenze der Rechenlast."""

import math

import numpy as np
import pytest

import nue_elicit as E
import nue_scenario as S
import nue_utility as U

CASE = S.CASES["Kapazitätsfall"]
RS = S.rho_star(CASE)


def test_zero_noise_gives_flip_share_zero_or_one():
    assert E.flip_formula(CASE, 0.9 * RS, 0.0) == 0.0 and E.flip_formula(CASE, 1.1 * RS, 0.0) == 0.0
    assert E.flip_formula(CASE, 0.9 * RS, 0.0, 1, 1.0) == 1.0            # Verschiebung über der Verzerrungsgrenze
    assert E.flip_formula(CASE, 1.1 * RS, 0.0, 1, -1.0) == 1.0
    sim = E.simulate(CASE, 0.9 * RS, 0.0, 1, runs=500, seed=1)
    assert sim.share == 0.0


def test_tie_at_the_threshold_follows_g_only_when_the_answer_is_above():
    """Gleichstand a = CE*: die dokumentierte Regel "G nur bei a > CE*" gibt K; die Person bei rho* wird als K gezählt, ohne Rauschen kippt nichts."""
    assert U.ce_lottery(RS, 100.0) == S.ce_star(CASE, 100.0)
    assert E.flip_formula(CASE, RS, 0.0) == 0.0
    assert E.flip_formula(CASE, RS, 0.0, 1, 1e-9) == 1.0                 # einen Hauch darüber: G


def test_single_question_and_huge_and_tiny_rho():
    assert 0.0 <= E.flip_formula(CASE, 0.9 * RS, 2.0, 1) <= 1.0
    assert U.ce_lottery(1e12, 100.0) == pytest.approx(50.0 - 100.0 ** 2 / (8e12), abs=1e-12) and U.rho_hat(50.0, 100.0) == math.inf
    assert U.ce_lottery(1e-3, 100.0) == pytest.approx(1e-3 * math.log(2), rel=1e-6)
    assert E.flip_formula(CASE, 1e12, 2.0) == pytest.approx(E.flip_formula(CASE, 1e6 * RS, 2.0), abs=1e-6)       # ab dort liegt die Antwort bei X/2


def test_small_stake_over_rho_has_no_cancellation():
    """X/rho klein: ln((1 + e^-z)/2) per log1p/expm1; bei rho = 1e7 gerade noch auf 1e-10 gleich der Normalnäherung X/2 - X^2/(8 rho)."""
    assert U.ce_lottery(1e7, 100.0) == pytest.approx(50.0 - 100.0 ** 2 / (8e7), abs=1e-10)


def test_answers_at_or_below_zero_and_at_or_above_half_x():
    a = np.array([-5.0, 0.0, 50.0, 70.0])
    rh = U.rho_hat(a, 100.0)
    assert list(rh) == [0.0, 0.0, math.inf, math.inf]
    sim = E.simulate(CASE, 0.5 * RS, 5.0, 1, runs=2000, seed=3)
    assert np.all(np.isfinite(sim.answers))


def test_rounding_step_larger_than_half_x():
    """h = 60 > X/2: a_min = 60, Schwelle 30; h = 200: a_min = 200, Schwelle 100 über X/2, alle wählen K (wahre G-Personen falsch)."""
    assert E.effective_threshold(S.ce_star(CASE, 100.0), 60.0) == 30.0
    lo, hi, art = E.wrong_band(CASE, 100.0, 200.0)
    assert lo == pytest.approx(RS) and hi == math.inf and art == "G gewählt als K"
    assert E.flip_formula(CASE, 2 * RS, 0.0, 1, 0.0, 100.0, 200.0) == 1.0
    assert E.flip_formula(CASE, 0.5 * RS, 0.0, 1, 0.0, 100.0, 200.0) == 0.0


def test_rounding_step_zero_means_no_rounding():
    cs = S.ce_star(CASE, 100.0)
    assert E.effective_threshold(cs, 0.0) == cs and E.wrong_band(CASE, 100.0, 0.0) is None
    a = np.array([1.234, 47.7])
    assert np.array_equal(E.round_half_up(a, 0.0), a)


def test_runs_times_questions_at_the_limit_is_capped_and_still_finishes():
    sim = E.simulate(CASE, 0.9 * RS, 2.0, 1000, 0.0, 100.0, 5.0, "jede", 40000, 5)
    assert sim.runs == E.MAX_DRAWS // 1000 and len(sim.answers) == sim.runs
    sim = E.simulate(CASE, 0.9 * RS, 2.0, 1000, runs=40000, seed=5)            # Mittel: nur eine Normalzahl je Lauf, kein Deckel
    assert sim.runs == 40000


def test_questions_needed_and_limits():
    assert E.questions_needed(CASE, RS, 2.0) == math.inf
    assert E.questions_needed(CASE, 0.9 * RS, 2.0) == 175 and E.questions_needed(CASE, 1.1 * RS, 2.0) == 261
    assert E.questions_needed(CASE, 0.9 * RS, 0.0) == 1
    assert E.s_max(CASE, 0.9 * RS) == pytest.approx(0.151, abs=1e-3) and E.s_max(CASE, 1.1 * RS) == pytest.approx(0.124, abs=1e-3)
