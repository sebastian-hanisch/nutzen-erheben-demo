"""Kennzahlen je Experiment und Verdikte (reine Funktionen: (Art, Text)); die App ruft st.<Art>(Text).

Zahlen in Texten: deutsches Dezimalkomma, Prozent mit einem Leerzeichen davor. Alles an Fehlern der Erhebung (Rauschen, Verzerrung, Rundung) ist
Annahme des Modells, nicht gemessen an Menschen."""

import math
from dataclasses import dataclass

import numpy as np

import nue_constants as C
import nue_elicit as E
import nue_scenario as S
import nue_utility as U


# ----------------------------------------------------------------------------------------------------------------- Formatierung
def fz(x: float, nd: int = 2) -> str:
    """Zahl mit Dezimalkomma; unendlich als Wort."""
    if math.isinf(x):
        return "unendlich"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def fs(x: float, nd: int = 2) -> str:
    """Zahl mit Vorzeichen."""
    return ("+" if x >= 0 else "") + fz(x, nd)


def pc(x: float, nd: int = 1) -> str:
    """Anteil (0 bis 1) als Prozentangabe mit Leerzeichen vor dem Zeichen."""
    return fz(100.0 * x, nd) + " %"


# ----------------------------------------------------------------------------------------------------------------- Einstellungen
@dataclass(frozen=True)
class Settings:
    fall: str = C.DEFAULT_FALL
    rho0: float = C.DEFAULT_RHO0
    X: int = C.DEFAULT_X
    s: float = C.DEFAULT_S
    m: int = C.DEFAULT_M
    runs: int = C.DEFAULT_RUNS
    seed: int = C.DEFAULT_SEED
    e: float = C.DEFAULT_E
    alpha: int = C.DEFAULT_ALPHA
    fenster: int = C.DEFAULT_FENSTER
    b: float = C.DEFAULT_B
    rund: str = C.DEFAULT_ROUND

    @property
    def case(self) -> S.Case:
        return S.CASES[self.fall]

    @property
    def h(self) -> float:
        return C.ROUND_OPTIONS[self.rund][0]

    @property
    def mode(self) -> str:
        return C.ROUND_OPTIONS[self.rund][1]


def settings_from_preset(preset: dict) -> Settings:
    return Settings(**preset)


# ----------------------------------------------------------------------------------------------------------------- Experiment 1
def exp1(st: Settings) -> dict:
    case, X = st.case, float(st.X)
    rs, cs = S.rho_star(case), S.ce_star(case, X)
    ce0 = E.true_answer(st.rho0, X)
    a = ce0 + st.e
    true_choice = "G" if st.rho0 > rs else "K"
    chosen = "G" if a > cs else "K"
    return {
        "rho0": st.rho0, "X": X, "rho_star": rs, "ce_star": cs, "ce0": ce0, "e": st.e, "answer": a, "rho_hat": U.rho_hat(a, X), "dce": abs(ce0 - cs),
        "true_choice": true_choice, "chosen": chosen, "gap": S.value_gap(case, st.rho0), "ratio": st.rho0 / rs,
    }


def verdict_von_hand(d: dict) -> tuple[str, str]:
    base = (f"Person ρ0 = {fz(d['rho0'])} GE: wahre Antwort {fz(d['ce0'])} GE, Schwelle {fz(d['ce_star'])} GE (ΔCE = {fz(d['dce'])} GE). ")
    if d["chosen"] != d["true_choice"]:
        return "warning", base + f"Mit dem Fehler e = {fs(d['e'])} GE wählt der Erheber {d['chosen']} statt {d['true_choice']}."
    # kippt erst bei einem Fehler jenseits des Abstands: für wahres K nach oben, für wahres G nach unten
    if d["true_choice"] == "K":
        grenze = f"über {fs(d['dce'])} GE"
    else:
        grenze = f"bei {fs(-d['dce'])} GE oder darunter"
    return "success", base + f"Mit dem Fehler e = {fs(d['e'])} GE bleibt die Wahl {d['true_choice']}; sie würde kippen, wenn e {grenze} läge."


# ----------------------------------------------------------------------------------------------------------------- Experiment 2
def exp2(st: Settings) -> dict:
    case, X = st.case, float(st.X)
    rs = S.rho_star(case)
    sim = E.simulate(case, st.rho0, st.s, st.m, 0.0, X, 0.0, "mittel", st.runs, st.seed)
    summary = E.rho_hat_summary(sim.answers, st.rho0, X)
    ratio_grid = np.geomspace(0.3, 4.0, 90)
    curve = [E.flip_formula(case, q * rs, st.s, st.m, 0.0, X) for q in ratio_grid]
    rows = E.ratio_table(case, C.RATIOS, st.s, st.m, 0.0, X)
    for i, row in enumerate(rows):
        sm = E.simulate(case, row["rho0"], st.s, st.m, 0.0, X, 0.0, "mittel", st.runs, st.seed + 1 + i)
        row["sim"], row["sim_se"] = sm.share, sm.se
    return {
        "ratio": st.rho0 / rs, "rho0": st.rho0, "s": st.s, "m": st.m, "runs": sim.runs, "seed": st.seed, "flip_formula": E.flip_formula(case, st.rho0, st.s, st.m, 0.0, X),
        "flip_sim": sim.share, "flip_se": sim.se, "inf_formula": E.inf_share_formula(case, st.rho0, st.s, st.m, 0.0, X), "summary": summary,
        "ratio_grid": ratio_grid, "curve": np.asarray(curve), "rows": rows, "rho_star": rs,
    }


def verdict_kippen(d: dict) -> tuple[str, str]:
    f = d["flip_formula"]
    text = (f"Person bei {fz(d['ratio'])} ρ* (ρ0 = {fz(d['rho0'], 1)} GE), s = {fz(d['s'])} GE, m = {d['m']}: {pc(f)} der Erhebungsläufe wählen anders "
            f"(Formel {pc(f)}; simuliert {pc(d['flip_sim'])} bei {d['runs']} Läufen, Zufalls-Seed {d['seed']}). "
            f"{pc(d['inf_formula'], 0)} der Antworten liefern gar kein endliches ρ̂.")
    if f >= 0.2:
        return "warning", text
    if f > 0.05:
        return "info", text
    return "success", text


# ----------------------------------------------------------------------------------------------------------------- Experiment 3
def exp3(st: Settings) -> dict:
    case, X = st.case, float(st.X)
    rs, cs = S.rho_star(case), S.ce_star(case, X)
    alpha, w = st.alpha / 100.0, st.fenster / 100.0
    near = [(1.0 - w) * rs, (1.0 + w) * rs]
    far = [0.5 * rs, 4.0 * rs]

    def loss(r):
        return E.flip_formula(case, r, st.s, st.m, 0.0, X) * S.value_gap(case, r)

    ratio_grid = np.geomspace(0.3, 3.5, 100)
    sim = E.simulate(case, st.rho0, st.s, st.m, 0.0, X, 0.0, "mittel", st.runs, st.seed)
    return {
        "alpha": alpha, "window": w, "s": st.s, "m": st.m, "X": X, "span": case.span, "ce_star": cs, "rho_star": rs,
        "s_max_near": [E.s_max(case, r, X, alpha, st.m) for r in near], "loss_near": [loss(r) for r in near], "loss_far": [loss(r) for r in far],
        "ratio_grid": ratio_grid,
        "s_max_curve": np.asarray([E.s_max(case, q * rs, X, alpha, st.m) for q in ratio_grid]),
        "flip_curve": np.asarray([E.flip_formula(case, q * rs, st.s, st.m, 0.0, X) for q in ratio_grid]),
        "loss_curve": np.asarray([loss(q * rs) for q in ratio_grid]),
        "evpi": E.evpi_bridge(case, st.rho0, sim.answers, X), "runs": sim.runs, "seed": st.seed, "rho0": st.rho0,
        "rows": E.ratio_table(case, C.RATIOS, st.s, st.m, 0.0, X, alpha=alpha),
    }


def verdict_genauigkeit(d: dict) -> tuple[str, str]:
    lo, hi = sorted(d["s_max_near"])
    cs = d["ce_star"]
    near_lo, near_hi = sorted(d["loss_near"])
    far_lo, far_hi = sorted(d["loss_far"])
    text = (f"Für höchstens {pc(d['alpha'], 0)} Kippen bei ±{fz(100 * d['window'], 0)} % um ρ* darf s nur {fz(lo)} bis {fz(hi)} GE betragen "
            f"({fz(100 * lo / cs)} bis {fz(100 * hi / cs)} % der Antwort an der Schwelle, bei m = {d['m']}). "
            f"Der Mehrverlust des Kippens (Verlust im Sicherheitsäquivalent der wahren Person gegen ihre beste Wahl) liegt bei s = {fz(d['s'])} GE dort bei "
            f"{fz(near_lo)} bis {fz(near_hi)} GE, bei 0,5 und 4 ρ* bei {fz(far_lo)} bis {fz(far_hi)} GE (Spanne von G {fz(d['span'], 0)} GE).")
    return "info", text


# ----------------------------------------------------------------------------------------------------------------- Experiment 4
def exp4(st: Settings) -> dict:
    case = st.case
    rows = E.stake_table(case, C.X_OPTIONS, st.s, C.STAKE_RATIOS)
    xs = np.geomspace(30.0, 1800.0, 80)
    return {"rows": rows, "s": st.s, "rho_star": S.rho_star(case), "X": float(st.X), "g_now": E.sensitivity(case, float(st.X)),
            "x_grid": xs, "g_curve": np.asarray([E.sensitivity(case, x) for x in xs])}


def verdict_einsatz(d: dict) -> tuple[str, str]:
    by = {r["X"]: r for r in d["rows"]}
    a = [pc(by[x]["abs_0.9"]) for x in (100, 400, 800)]
    r = [pc(by[x]["rel_0.9"]) for x in (100, 400, 800)]
    text = (f"Person bei 0,9 ρ*, absolutes Rauschen {fz(d['s'])} GE: Kippen {a[0]} bei X = 100, {a[1]} bei X = 400, {a[2]} bei X = 800. "
            f"Mit relativem Rauschen von {fz(d['s'])} % des Einsatzes: {r[0]}, {r[1]}, {r[2]}: der Gewinn des großen Einsatzes ist bei absolutem Rauschen groß und bei mitwachsendem Rauschen deutlich kleiner. "
            "Dass jemand bei einem Einsatz von 800 GE dieselbe Risikotoleranz zeigt wie bei 100 GE, ist hier vorausgesetzt.")
    return "info", text


# ----------------------------------------------------------------------------------------------------------------- Experiment 5
def exp5(st: Settings) -> dict:
    case, X = st.case, float(st.X)
    rs, cs = S.rho_star(case), S.ce_star(case, X)
    h, mode, b, rho0 = st.h, st.mode, st.b, st.rho0
    ms = C.SWEEP_M

    def flips(bb, hh):
        return [E.flip_formula(case, rho0, st.s, m, bb, X, hh, mode) for m in ms]

    sim = E.simulate(case, rho0, st.s, st.m, b, X, h, mode, st.runs, st.seed)
    ce0 = E.true_answer(rho0, X)
    return {
        "ms": ms, "plain": flips(0.0, 0.0), "biased": flips(b, 0.0), "rounded": flips(0.0, h),
        "limit_plain": E.flip_formula(case, rho0, 0.0, 1, 0.0, X), "limit_biased": E.flip_formula(case, rho0, 0.0, 1, b, X),
        "limit_rounded": E.flip_formula(case, rho0, 0.0, 1, 0.0, X, h, mode),
        "bias_limit": abs(ce0 - cs), "bias_limit_pct": 100.0 * abs(ce0 - cs) / ce0, "ce0": ce0, "ce_star": cs,
        "shift": E.effective_threshold(cs, h) - cs if h > 0 else 0.0, "band": E.wrong_band(case, X, h), "h": h, "mode": mode, "b": b,
        "m5": E.questions_needed(case, rho0, st.s, X, 0.05), "flip_now": sim.share, "flip_now_se": sim.se, "runs": sim.runs,
        "formula_now": E.flip_formula(case, rho0, st.s, st.m, b, X, h, mode), "m": st.m, "s": st.s, "rho0": rho0, "ratio": rho0 / rs,
        "plain_1": E.flip_formula(case, rho0, st.s, 1, 0.0, X), "biased_1": E.flip_formula(case, rho0, st.s, 1, b, X),
        "biased_100": E.flip_formula(case, rho0, st.s, 100, b, X), "plain_100": E.flip_formula(case, rho0, st.s, 100, 0.0, X),
    }


def verdict_falle(d: dict) -> tuple[str, str]:
    kopf = f"Person bei {fz(d['ratio'])} ρ* (ρ0 = {fz(d['rho0'], 1)} GE), s = {fz(d['s'])} GE: "
    teile = []
    if d["b"] == 0.0:
        if math.isinf(d["m5"]):
            teile.append("Ohne Verzerrung sinkt das Kippen bei ρ0 = ρ* mit keiner Zahl von Fragen unter 50 %")
        elif d["m5"] == 1:
            teile.append(f"Ohne Verzerrung kippt die Wahl schon bei einer Frage nur in {pc(d['plain_1'], 0)} der Läufe (höchstens 5 %)")
        else:
            teile.append(f"Ohne Verzerrung sinkt das Kippen mit {d['m5']} Fragen auf höchstens 5 % (von {pc(d['plain_1'], 0)} bei m = 1)")
    else:
        richtung = "steigt" if d["biased_100"] > d["biased_1"] else "sinkt"
        teile.append(f"Mit b = {fs(d['b'])} GE {richtung} das Kippen von {pc(d['biased_1'], 0)} (m = 1) auf {pc(d['biased_100'], 0)} (m = 100); "
                     f"ohne Verzerrung wären es {pc(d['plain_1'], 0)} und {pc(d['plain_100'], 0)}")
    if d["band"] is not None:
        lo, hi, _ = d["band"]
        art = "jede einzelne Antwort" if d["mode"] == "jede" else "das Mittel"
        teile.append(f"Wird {art} auf {fz(d['h'], 1)} GE gerundet, verschiebt sich die Schwelle um {fs(d['shift'], 3)} GE, und alle Personen von {fz(lo, 0)} bis "
                     f"{fz(hi, 0)} GE wählen auch ohne Rauschen falsch")
    text = kopf + "; ".join(teile) + ". Wiederholen mittelt das Rauschen, nicht die Verschiebung."
    wirkt = d["b"] != 0.0 or d["band"] is not None
    return ("warning" if wirkt else "info"), text


# ----------------------------------------------------------------------------------------------------------------- Kernfragen
def kern3(st: Settings) -> dict:
    """Was hilft? Kippanteil (Formel) der gewählten Person unter den Maßnahmen der dritten Kernfrage; alle ohne Rundung."""
    case, X, rho0, s = st.case, float(st.X), st.rho0, st.s
    return {
        "s": s, "m": st.m, "X": X, "ratio": rho0 / S.rho_star(case),
        "base": E.flip_formula(case, rho0, s, st.m, 0.0, X),
        "m100": E.flip_formula(case, rho0, s, 100, 0.0, X),
        "x400": E.flip_formula(case, rho0, s, st.m, 0.0, 400.0),
        "s_tenth": E.flip_formula(case, rho0, s / 10.0, st.m, 0.0, X),
        "bias_m100": E.flip_formula(case, rho0, s, 100, 0.5, X),
    }


def verdict_kern1(d: dict) -> tuple[str, str]:
    return "info", (f"Die Wahl zwischen G und K hängt nicht an ρ selbst, sondern an der Antwort: G genau dann, wenn die Antwort über {fz(d['ce_star'])} GE liegt "
                    f"(das entspricht ρ* = {fz(d['rho_star'], 1)} GE; Lotterie 0 oder {fz(d['X'], 0)} GE). Die Person antwortet wahr {fz(d['ce0'])} GE; "
                    f"aus der gemessenen Antwort {fz(d['answer'])} GE folgt ρ̂ = {fz(d['rho_hat'], 1)} GE.")


def verdict_kern2(d2: dict, d3: dict) -> tuple[str, str]:
    lo, hi = sorted(d3["s_max_near"])
    return "info", (f"Antwortrauschen ändert die Wahl dieser Person in {pc(d2['flip_formula'])} der Erhebungsläufe (s = {fz(d2['s'])} GE, m = {d2['m']}). "
                    f"Damit höchstens {pc(d3['alpha'], 0)} der Läufe kippen, darf s bei Personen ab ±{fz(100 * d3['window'], 0)} % neben ρ* nur {fz(lo)} bis {fz(hi)} GE betragen.")


def verdict_kern3(d: dict) -> tuple[str, str]:
    return "info", (f"Kippanteil der Person bei s = {fz(d['s'])} GE, m = {d['m']}, X = {fz(d['X'], 0)} GE: {pc(d['base'])}. Mit 100 Fragen: {pc(d['m100'])}; "
                    f"mit Einsatz 400 GE (absolutes Rauschen): {pc(d['x400'])}; mit zehnmal genaueren Antworten (s = {fz(d['s'] / 10, 3)} GE): {pc(d['s_tenth'])}. "
                    f"Kommt eine Verschiebung von +0,5 GE dazu, bringen 100 Fragen {pc(d['bias_m100'])}: Wiederholen und Genauigkeit fangen das Rauschen ab, nicht die Verschiebung.")
