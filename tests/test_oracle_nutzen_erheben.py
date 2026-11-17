"""Orakel-Tests: die Kernroutinen gegen einen anderen Rechenweg (scipy, decimal mit 50 Stellen, Quadratur, Aufzählung, Brüche, Simulation).

Orakel je Größe:
- Sicherheitsäquivalent der Lotterie: numerischer Nutzen mit brentq (scipy), decimal (50 Stellen), die Formel der Nachbar-Demo kuchen-vergroessern-demo
  (CE = -(1/gamma) ln E exp(-gamma x) mit gamma = 1/rho, hier nachgeschrieben), Normalnäherung bei sehr großem rho.
- Umkehrung rho_hat: brentq; Entscheidung über die Schwelle gleich Entscheidung über rho_hat.
- Schwelle rho*: Raster, Bisektion (decimal), brentq.
- Kippanteil: Quadratur (scipy.integrate.quad), Aufzählung (Mittelpunktregel), diskretes Rauschen in exakten Brüchen, Simulation mit dem Zufallsstrom der Demo.
- Empfindlichkeit g: zentrale Differenz und Grenzwert ln 2.
- Rundung: Aufzählung über ein Raster von rho0 gegen die Verschiebungsregel und das Band; Gitternäherung gegen Simulation (nur die vier gemessenen Zellen).
- EVPI(Sicherheitsäquivalent): Handformel mit math.

Plattform: Simulationszählungen als Band (4 Standardfehler), Formelwerte mit Toleranz, nie bitgleich."""

import decimal
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import nue_elicit as E
import nue_scenario as S
import nue_utility as U

scipy_opt = pytest.importorskip("scipy.optimize")
scipy_int = pytest.importorskip("scipy.integrate")
scipy_stats = pytest.importorskip("scipy.stats")

CASE = S.CASES["Kapazitätsfall"]
RS = S.rho_star(CASE)
CS = S.ce_star(CASE, 100.0)
D = decimal.Decimal


def _dec_ce(rho, X):
    ctx = decimal.Context(prec=50)
    return -D(rho) * ctx.ln((1 + ctx.exp(-D(X) / D(rho))) / 2)


# ------------------------------------------------------------------------------------------------------- Sicherheitsäquivalent
@pytest.mark.parametrize("X", [50.0, 100.0, 400.0, 1600.0])
def test_ce_lottery_against_numeric_utility_decimal_and_gamma_formula(X):
    for rho in (3.0, 20.0, 100.0, 555.8, 3000.0, 1e5):
        u = lambda x: 1.0 - math.exp(-x / rho)
        eu = 0.5 * u(0.0) + 0.5 * u(X)
        ce_num = scipy_opt.brentq(lambda c: u(c) - eu, -1.0, X, xtol=1e-14, rtol=1e-14)
        gamma = 1.0 / rho
        ce_gamma = -(1.0 / gamma) * math.log(0.5 + 0.5 * math.exp(-gamma * X))
        got = U.ce_lottery(rho, X)
        assert got == pytest.approx(ce_num, rel=1e-8, abs=1e-9)
        assert got == pytest.approx(ce_gamma, rel=1e-9)
        assert got == pytest.approx(float(_dec_ce(rho, X)), rel=1e-12)


def test_ce_lottery_for_huge_rho_against_the_normal_approximation():
    """Lotterie 0 oder 100 hat Varianz X^2/4: CE = mu - sigma^2/(2 rho) = X/2 - X^2/(8 rho); ab rho = 1e5 stimmt das auf 1e-9 (nächster Term etwa X^4/(192 rho^3)), ab 1e7 auf 1e-14 (keine Auslöschung)."""
    for rho in (1e5, 1e6, 1e7, 1e9):
        assert U.ce_lottery(rho, 100.0) == pytest.approx(50.0 - 100.0 ** 2 / (8 * rho), abs=1e-9 if rho < 1e7 else 1e-13)


def test_ce_cara_against_quadrature_of_a_normal_lottery_and_the_discrete_formula():
    for mu, sg, rho in ((50.0, 40.0, 100.0), (0.0, 25.0, 30.0)):
        eu, _ = scipy_int.quad(lambda t: (1 - math.exp(-t / rho)) * scipy_stats.norm.pdf(t, mu, sg), mu - 12 * sg, mu + 12 * sg, epsabs=1e-13, epsrel=1e-13, limit=400)
        ce_num = scipy_opt.brentq(lambda c: (1 - math.exp(-c / rho)) - eu, -2000, 2000, xtol=1e-12)
        assert ce_num == pytest.approx(mu - sg ** 2 / (2 * rho), abs=1e-6)
    for rho in (20.0, 555.8, 1e4):
        direct = -rho * math.log(0.5 * math.exp(-200 / rho) + 0.5 * math.exp(100 / rho))
        assert S.ce_g(CASE, rho) == pytest.approx(direct, rel=1e-12)


# ------------------------------------------------------------------------------------------------------- Umkehrung und Entscheidung
def test_inverse_against_brentq_and_round_trip():
    rng = np.random.default_rng(5)
    for rho in rng.uniform(10, 3000, 60):
        a = U.ce_lottery(rho, 100.0)
        assert U.rho_hat(a, 100.0) == pytest.approx(rho, rel=1e-6)
        ref = scipy_opt.brentq(lambda t: U.ce_lottery(t, 100.0) - a, 1e-3, 1e9, xtol=1e-12)
        assert U.rho_hat(a, 100.0) == pytest.approx(ref, rel=1e-6)
        assert U.ce_lottery(U.rho_hat(a, 100.0), 100.0) == pytest.approx(a, abs=1e-9)


@pytest.mark.parametrize("X", [100.0, 400.0])
def test_decision_over_the_threshold_equals_decision_over_rho_hat(X):
    cs = S.ce_star(CASE, X)
    answers = np.linspace(0.5, X / 2 + 5, 4001)
    answers = answers[np.abs(answers - cs) > 1e-6]
    via_rho = U.rho_hat(answers, X) > RS
    assert np.array_equal(via_rho, answers > cs)


# ------------------------------------------------------------------------------------------------------- Schwelle
def test_rho_star_against_raster_bisection_in_decimals_and_brentq():
    grid = np.arange(1.0, 600.0, 0.5)
    g = np.array([S.ce_g(CASE, r) > 30.0 for r in grid])
    flip = grid[np.argmax(g)]
    assert RS < flip <= RS + 0.5 + 1e-9 and np.all(g[grid >= flip]) and not np.any(g[grid < flip])
    ref = scipy_opt.brentq(lambda r: S.ce_g(CASE, r) - 30.0, 5, 1e5, xtol=1e-12)
    assert RS == pytest.approx(ref, abs=1e-8)
    ctx = decimal.Context(prec=50)
    f = lambda r: -r * ctx.ln((ctx.exp(-D(200) / r) + ctx.exp(D(100) / r)) / 2) - 30
    lo, hi = D(100), D(3000)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    assert RS == pytest.approx(float(lo), abs=1e-9)


# ------------------------------------------------------------------------------------------------------- Kippanteil
def test_flip_formula_against_quadrature_and_enumeration():
    for q in (0.5, 0.8, 0.9, 1.1, 1.25, 2.0, 4.0):
        r0 = q * RS
        ce0 = U.ce_lottery(r0, 100.0)
        for s in (1.0, 2.0, 5.0, 10.0):
            for m in (1, 4):
                sd = s / math.sqrt(m)
                formula = E.flip_formula(CASE, r0, s, m)
                if ce0 < CS:
                    quad = scipy_int.quad(lambda a: scipy_stats.norm.pdf(a, ce0, sd), CS, ce0 + 40 * sd, epsabs=1e-13, epsrel=1e-13)[0]
                else:
                    quad = scipy_int.quad(lambda a: scipy_stats.norm.pdf(a, ce0, sd), ce0 - 40 * sd, CS, epsabs=1e-13, epsrel=1e-13)[0]
                assert formula == pytest.approx(quad, abs=1e-10)
                n = 100000
                lo, hi = ce0 - 12 * sd, ce0 + 12 * sd
                xs = lo + (np.arange(n) + 0.5) * (hi - lo) / n
                w = scipy_stats.norm.pdf(xs, ce0, sd) * (hi - lo) / n
                enum = float(np.sum(w[(xs > CS) if ce0 < CS else (xs < CS)]))
                assert formula == pytest.approx(enum, abs=1e-4)


def test_flip_formula_against_discrete_noise_in_exact_fractions():
    """Diskretes Rauschen e = 0,1 (B - 800), B ~ Binomial(1600, 1/2), SD 2 GE: Kippen als exakter Bruch gegen Phi; Unterschied unter 0,01 (Person bei 0,9 rho*)."""
    n = 1600
    a0 = Fr(str(round(U.ce_lottery(0.9 * RS, 100.0), 9)))
    cs = Fr(str(round(CS, 9)))
    kipp = sum(Fr(math.comb(n, k), 2 ** n) for k in range(n + 1) if a0 + Fr(1, 10) * (k - n // 2) > cs)
    assert sum(Fr(math.comb(n, k), 2 ** n) for k in range(n + 1)) == 1
    assert isinstance(kipp, Fr)
    assert float(kipp) == pytest.approx(E.flip_formula(CASE, 0.9 * RS, 2.0), abs=0.01)
    assert float(kipp) == pytest.approx(0.4503, abs=5e-4)


def test_flip_formula_against_the_simulation_in_the_demos_own_stream():
    worst = 0.0
    cells = [(q, s, m) for q in (0.5, 0.9, 1.1, 2.0) for s in (1.0, 2.0, 5.0) for m in (1, 4)]
    for i, (q, s, m) in enumerate(cells):
        sim = E.simulate(CASE, q * RS, s, m, runs=20000, seed=100 + i)
        f = E.flip_formula(CASE, q * RS, s, m)
        se = math.sqrt(max(f * (1 - f), 1e-9) / sim.runs)
        worst = max(worst, abs(sim.share - f) / se)
    assert worst < 4.0


def test_flip_with_bias_and_rounding_against_the_simulation():
    cells = [(0.9, 2.0, 1, 0.5, 0.0), (0.9, 2.0, 16, 1.0, 0.0), (1.1, 2.0, 4, -0.5, 0.0), (0.9, 2.0, 1, 0.0, 1.0), (0.9, 2.0, 1, 0.0, 10.0), (1.1, 2.0, 1, 0.0, 10.0)]
    for i, (q, s, m, b, h) in enumerate(cells):
        sim = E.simulate(CASE, q * RS, s, m, b, 100.0, h, "mittel", 40000, 200 + i)
        f = E.flip_formula(CASE, q * RS, s, m, b, 100.0, h, "mittel")
        assert abs(sim.share - f) < 4 * math.sqrt(max(f * (1 - f), 1e-9) / sim.runs) + 1e-3


def test_infinite_share_formula_against_simulation():
    for q, s in ((1.0, 2.0), (1.0, 5.0), (4.0, 5.0)):
        r0 = q * RS
        f = E.inf_share_formula(CASE, r0, s)
        sim = E.simulate(CASE, r0, s, runs=40000, seed=7)
        assert abs(float(np.mean(sim.answers >= 50.0)) - f) < 4 * math.sqrt(f * (1 - f) / 40000)


# ------------------------------------------------------------------------------------------------------- Empfindlichkeit
def test_sensitivity_against_central_difference_and_limit():
    for z in (0.01, 0.1, 0.18, 0.5, 1.0, 2.0, 5.0, 20.0):
        rho = 300.0
        X = z * rho
        h = 1e-4 * rho
        fd = (U.ce_lottery(rho + h, X) - U.ce_lottery(rho - h, X)) / (2 * h)
        assert U.g_sens(z) == pytest.approx(fd, abs=1e-6)
    zs = np.linspace(0.01, 30, 3000)
    assert np.all(np.diff(U.g_sens(zs)) > 0)
    assert U.g_sens(40.0) == pytest.approx(math.log(2), abs=1e-6)


def test_delta_method_against_simulation_for_a_small_standard_deviation():
    """X = 1600: SD(rho_hat) = s/g = 4,12 GE (Delta-Methode) gegen die Streuung der simulierten Schätzungen, 5 % Toleranz."""
    sim = E.simulate(CASE, RS, 2.0, 1, 0.0, 1600.0, 0.0, "mittel", 40000, 11)
    rh = U.rho_hat(sim.answers, 1600.0)
    assert float(np.std(rh)) == pytest.approx(E.sd_rho_hat(CASE, 1600.0, 2.0), rel=0.05)


# ------------------------------------------------------------------------------------------------------- Rundung
def test_rounding_against_enumeration_over_a_raster_of_persons():
    rho_grid = np.linspace(0.2, 5.0, 24001) * RS
    ce_grid = U.ce_lottery(rho_grid, 100.0)
    wahr_g = rho_grid > RS
    for h in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0):
        t_eff = E.effective_threshold(CS, h)
        assert abs(t_eff - CS) <= h / 2 + 1e-12
        chosen_g = E.round_half_up(ce_grid, h) > CS
        wrong = chosen_g != wahr_g
        assert np.array_equal(wrong, (ce_grid >= t_eff) != wahr_g)                     # Verschiebungsregel
        band = E.wrong_band(CASE, 100.0, h)
        if band is None:
            assert not wrong.any()
        else:
            lo, hi, richtung = band
            if t_eff < CS:           # wahre Wahl K, gerundet G: Personen von rho_hat(t_eff) bis rho*
                inside = (rho_grid >= lo) & (rho_grid <= hi)
                assert richtung == "K gewählt als G"
            else:                    # wahre Wahl G, gerundet K: Personen über rho* bis rho_hat(t_eff)
                inside = (rho_grid > lo) & (rho_grid < hi)
            assert np.array_equal(wrong, inside)


def test_rounding_shift_rule_in_exact_fractions():
    """Rundung auf h (.5 nach oben) liegt über c genau dann, wenn die rohe Antwort mindestens a_min - h/2 beträgt (7 Schrittweiten, 5001 Antworten, in Brüchen)."""
    c = Fr(str(round(CS, 6)))
    for h in (Fr(1, 10), Fr(1, 2), Fr(1), Fr(2), Fr(5), Fr(10), Fr(25)):
        a_min = h * (c // h + 1)
        t_eff = a_min - h / 2
        assert abs(t_eff - c) <= h / 2
        for k in range(0, 5001):
            a = Fr(k, 100)
            assert (h * ((a / h + Fr(1, 2)) // 1) > c) == (a >= t_eff)


def test_grid_approximation_for_each_answer_against_simulation(monkeypatch):
    """Die Gitternäherung (Gitter h/m, Varianz plus h^2/12) trifft die Simulation in den vier gemessenen Zellen auf 0,012."""
    monkeypatch.setattr(E, "MAX_DRAWS", 400_000)
    for i, (h, s, m) in enumerate(((5.0, 2.0, 16), (5.0, 5.0, 16), (5.0, 5.0, 100), (1.0, 2.0, 16))):
        sim = E.simulate(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, "jede", 100000, 300 + i)
        f = E.flip_formula(CASE, 0.9 * RS, s, m, 0.0, 100.0, h, "jede")
        assert abs(sim.share - f) < 0.012, (h, s, m, sim.share, f)


# ------------------------------------------------------------------------------------------------------- EVPI
def test_evpi_against_the_hand_formula():
    def hand(rho):
        perf = -rho * math.log(0.5 * math.exp(-200 / rho) + 0.5 * math.exp(-30 / rho))
        ce_g = -rho * math.log(0.5 * math.exp(-200 / rho) + 0.5 * math.exp(100 / rho))
        return perf - max(ce_g, 30.0)

    for rho in (20.0, 50.0, RS, 1000.0):
        assert S.evpi_se(CASE, rho) == pytest.approx(hand(rho), abs=1e-9)
    assert S.evpi_se(CASE, 20.0) == pytest.approx(13.859, abs=1e-3)
    assert S.evpi_se(CASE, RS) == pytest.approx(78.526, abs=1e-3)
    assert S.evpi_se(CASE, math.inf) == 65.0                                   # 0,5 * 200 + 0,5 * 30 - 50
    arr = S.evpi_se(CASE, np.array([20.0, RS, math.inf]))
    assert arr == pytest.approx([13.8589, 78.5256, 65.0], abs=1e-3)
