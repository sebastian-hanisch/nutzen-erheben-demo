"""Eigenschaftstests (metamorph): Aussagen über die Erhebung, die ohne bekanntes Ergebnis gelten müssen (je 20 bis 2000 Zufallsfälle, fester Zufalls-Seed)."""

import math

import numpy as np
import pytest

import nue_elicit as E
import nue_scenario as S
import nue_utility as U

CASE = S.CASES["Kapazitätsfall"]
RS = S.rho_star(CASE)


def _rng(seed):
    return np.random.default_rng(seed)


def test_scaling_all_ge_amounts_scales_the_threshold_and_keeps_the_flip_share():
    rng = _rng(1)
    for _ in range(30):
        c = float(rng.uniform(0.1, 8.0))
        scaled = S.Case("skaliert", tuple(c * x for x in CASE.g_payoffs), CASE.g_probs, c * CASE.k_sure)
        assert S.rho_star(scaled) == pytest.approx(c * RS, rel=1e-9)
        X, q, s, m = 100.0, float(rng.uniform(0.3, 3.0)), float(rng.uniform(0.2, 6.0)), int(rng.integers(1, 40))
        b, h = float(rng.uniform(-1.5, 1.5)), float(rng.choice([0.0, 0.5, 1.0, 5.0]))
        assert S.ce_star(scaled, c * X) == pytest.approx(c * S.ce_star(CASE, X), rel=1e-9)
        for mode in ("mittel", "jede"):
            a = E.flip_formula(CASE, q * RS, s, m, b, X, h, mode)
            z = E.flip_formula(scaled, q * c * RS, c * s, m, c * b, c * X, c * h, mode)
            assert z == pytest.approx(a, abs=1e-7)


def test_flip_share_of_m_questions_equals_one_question_with_noise_over_sqrt_m():
    rng = _rng(2)
    for _ in range(50):
        q, s, m, b = float(rng.uniform(0.3, 3.0)), float(rng.uniform(0.1, 8.0)), int(rng.integers(1, 500)), float(rng.uniform(-1, 1))
        assert E.flip_formula(CASE, q * RS, s, m, b) == pytest.approx(E.flip_formula(CASE, q * RS, s / math.sqrt(m), 1, b), abs=1e-12)


def test_person_at_the_threshold_flips_in_half_of_the_runs():
    for s in (0.5, 2.0, 7.0):
        for m in (1, 4, 100):
            assert E.flip_formula(CASE, RS, s, m) == pytest.approx(0.5, abs=1e-12)


def test_flip_share_falls_with_distance_to_the_threshold_and_rises_with_noise():
    rng = _rng(3)
    for _ in range(40):
        s, m = float(rng.uniform(0.3, 6.0)), int(rng.integers(1, 20))
        below = np.sort(rng.uniform(0.2, 0.999, 8)) * RS                       # wachsender Abstand von rechts nach links
        flips = [E.flip_formula(CASE, r, s, m) for r in below]
        assert all(a <= b + 1e-15 for a, b in zip(flips, flips[1:]))
        above = np.sort(rng.uniform(1.001, 6.0, 8)) * RS
        flips = [E.flip_formula(CASE, r, s, m) for r in above]
        assert all(a >= b - 1e-15 for a, b in zip(flips, flips[1:]))
        q = float(rng.uniform(0.3, 3.0))
        assert E.flip_formula(CASE, q * RS, s, m) <= E.flip_formula(CASE, q * RS, 2 * s, m) + 1e-15


def test_true_answer_grows_in_rho_with_the_limits_zero_and_half_x():
    rho = np.geomspace(1e-2, 1e9, 400)
    assert np.all(np.diff(U.ce_lottery(rho, 100.0)) > 0)
    assert U.ce_lottery(1e-4, 100.0) == pytest.approx(1e-4 * math.log(2), rel=1e-6)
    assert U.ce_lottery(1e12, 100.0) == pytest.approx(50.0 - 100.0 ** 2 / (8e12), abs=1e-12)


def test_vanishing_rounding_step_gives_the_unrounded_flip_share():
    rng = _rng(4)
    for _ in range(30):
        q, s, m = float(rng.uniform(0.3, 3.0)), float(rng.uniform(0.5, 5.0)), int(rng.integers(1, 30))
        assert E.flip_formula(CASE, q * RS, s, m, 0.0, 100.0, 1e-9) == pytest.approx(E.flip_formula(CASE, q * RS, s, m), abs=1e-6)


def test_mirroring_the_bias_mirrors_the_statement_about_the_threshold():
    """Kippen für wahres K bei Verzerrung b gleich Kippen für wahres G bei -b, wenn der Abstand zur Schwelle gleich ist."""
    rng = _rng(5)
    for _ in range(40):
        q = float(rng.uniform(0.3, 0.98))
        a_low = U.ce_lottery(q * RS, 100.0)
        rho_up = U.rho_hat(2 * S.ce_star(CASE, 100.0) - a_low, 100.0)            # Gegenstück jenseits der Schwelle, gleicher Abstand
        if not math.isfinite(rho_up):
            continue
        s, m, b = float(rng.uniform(0.3, 5)), int(rng.integers(1, 30)), float(rng.uniform(-2, 2))
        assert E.flip_formula(CASE, q * RS, s, m, b) == pytest.approx(E.flip_formula(CASE, rho_up, s, m, -b), abs=1e-9)


def test_beyond_the_bias_limit_repeating_makes_the_flip_share_grow():
    """Für eine Verzerrung über der Verzerrungsgrenze wächst das Kippen mit m und strebt gegen 1 (2000 Zufallsfälle, beide Richtungen)."""
    rng = _rng(6)
    for _ in range(2000):
        q = float(rng.uniform(0.3, 3.5))
        if abs(q - 1) < 0.02:
            continue
        r0 = q * RS
        dce = E.gap_to_threshold(CASE, r0)
        direction = 1.0 if r0 < RS else -1.0                                    # wahres K: Verschiebung nach oben kippt; wahres G: nach unten
        b = direction * dce * float(rng.uniform(1.05, 3.0))
        s = float(rng.uniform(0.2, 5.0))
        flips = [E.flip_formula(CASE, r0, s, m, b) for m in (1, 4, 16, 100, 10000)]
        assert all(a <= c + 1e-12 for a, c in zip(flips, flips[1:])) and flips[0] > 0.5 - 1e-9
        assert E.flip_formula(CASE, r0, 0.0, 1, b) == 1.0


def test_below_the_bias_limit_repeating_makes_the_flip_share_fall():
    rng = _rng(7)
    for _ in range(500):
        q = float(rng.uniform(0.3, 3.5))
        if abs(q - 1) < 0.02:
            continue
        r0 = q * RS
        dce = E.gap_to_threshold(CASE, r0)
        direction = 1.0 if r0 < RS else -1.0
        b = direction * dce * float(rng.uniform(0.0, 0.9))
        s = float(rng.uniform(0.2, 5.0))
        flips = [E.flip_formula(CASE, r0, s, m, b) for m in (1, 4, 16, 100, 10000)]
        assert all(a >= c - 1e-12 for a, c in zip(flips, flips[1:]))


def test_same_seed_gives_the_same_output_and_runs_form_a_prefix_stream():
    a = E.simulate(CASE, 0.9 * RS, 2.0, 4, runs=3000, seed=21)
    b = E.simulate(CASE, 0.9 * RS, 2.0, 4, runs=3000, seed=21)
    assert np.array_equal(a.answers, b.answers) and a.share == b.share
    longer = E.simulate(CASE, 0.9 * RS, 2.0, 4, runs=9000, seed=21)
    assert np.array_equal(longer.answers[:3000], a.answers)                 # Reihenfolge und Länge ändern die ersten Läufe nicht
    other = E.simulate(CASE, 0.9 * RS, 2.0, 4, runs=3000, seed=22)
    assert not np.array_equal(other.answers, a.answers)


def test_rounding_shift_stays_within_half_a_step():
    rng = _rng(8)
    for _ in range(200):
        cs = float(rng.uniform(1, 90))
        h = float(rng.choice([0.1, 0.5, 1, 2, 5, 10, 25]))
        shift = E.effective_threshold(cs, h) - cs
        assert -h / 2 - 1e-12 < shift <= h / 2 + 1e-12


def test_round_half_up_is_idempotent_and_within_half_a_step():
    rng = _rng(9)
    a = rng.uniform(-5, 60, 500)
    for h in (0.5, 1.0, 5.0):
        r = E.round_half_up(a, h)
        assert np.all(np.abs(r - a) <= h / 2 + 1e-12) and np.array_equal(E.round_half_up(r, h), r)


def test_sd_of_the_estimate_shrinks_with_the_stake():
    sds = [E.sd_rho_hat(CASE, X, 2.0) for X in (50, 100, 200, 400, 800, 1600)]
    assert all(a > b for a, b in zip(sds, sds[1:]))
