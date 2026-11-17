"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

import nue_scenario as S

# Allgemeine Einstellungen (Seitenleiste)
FALL_OPTIONS = tuple(S.CASES)
DEFAULT_FALL = S.DEFAULT_CASE
RHO0_MIN, RHO0_MAX, RHO0_STEP, DEFAULT_RHO0 = 20.0, 3000.0, 0.01, 500.0
X_OPTIONS, DEFAULT_X = (50, 100, 200, 400, 800, 1600), 100
S_MIN, S_MAX, S_STEP, DEFAULT_S = 0.0, 10.0, 0.05, 2.0
M_OPTIONS, DEFAULT_M = (1, 2, 3, 4, 6, 8, 12, 16, 25, 32, 50, 64, 100, 175, 250, 400, 630, 1000), 1
RUNS_OPTIONS, DEFAULT_RUNS = (1000, 2000, 5000, 10000, 20000, 40000), 20000
SEED_MAX, DEFAULT_SEED = 999999, 15
# Experimentregler (Hauptbereich)
E_MIN, E_MAX, E_STEP, DEFAULT_E = -3.0, 3.0, 0.05, 0.3
ALPHA_MIN, ALPHA_MAX, DEFAULT_ALPHA = 1, 20, 5            # höchster Anteil Kippen in Prozent
FENSTER_MIN, FENSTER_MAX, FENSTER_STEP, DEFAULT_FENSTER = 5, 50, 5, 10   # Fenster um rho* in Prozent
B_MIN, B_MAX, B_STEP, DEFAULT_B = -2.0, 2.0, 0.05, 0.0
H_STEPS = (0.5, 1.0, 2.0, 5.0, 10.0)


def _de(x: float) -> str:
    return f"{x:g}".replace(".", ",")


NO_ROUND = "keine Rundung"
ROUND_OPTIONS = {NO_ROUND: (0.0, "mittel")}
for _h in H_STEPS:
    ROUND_OPTIONS[f"Mittel auf {_de(_h)} GE"] = (_h, "mittel")
for _h in H_STEPS:
    ROUND_OPTIONS[f"jede Antwort auf {_de(_h)} GE"] = (_h, "jede")
DEFAULT_ROUND = NO_ROUND

RATIOS = (0.5, 0.8, 0.9, 1.1, 1.25, 2.0, 4.0)       # Verhältnisse rho0/rho* der Tabellen
STAKE_RATIOS = (0.9, 1.1)
SWEEP_M = (1, 2, 4, 8, 16, 32, 64, 100, 175, 250, 400, 630, 1000)

COLOR_TRUE = "#2F6B65"
COLOR_THRESHOLD = "#c0392b"
COLOR_ANSWER = "#4c78a8"
COLOR_OTHER = "#e0a030"
COLOR_GREY = "rgba(150,150,150,0.55)"

BASE = {
    "fall": DEFAULT_FALL, "rho0": DEFAULT_RHO0, "X": DEFAULT_X, "s": DEFAULT_S, "m": DEFAULT_M, "runs": DEFAULT_RUNS, "seed": DEFAULT_SEED,
    "e": DEFAULT_E, "alpha": DEFAULT_ALPHA, "fenster": DEFAULT_FENSTER, "b": DEFAULT_B, "rund": DEFAULT_ROUND,
}


def _preset(**over) -> dict:
    return {**BASE, **over}


STANDARD_PRESET = "Kapazitätsfall: Person bei 0,9 ρ* (Voreinstellung)"
PRESETS = {
    STANDARD_PRESET: _preset(),
    "Von Hand (Brüche, r = 1/2)": _preset(rho0=36.07, e=0.0),
    "Person weit von der Schwelle (0,5 ρ*)": _preset(rho0=277.9, e=0.0),
    "Gerundete Antwort (h = 1)": _preset(rho0=520.0, s=0.0, e=0.0, runs=2000, rund="Mittel auf 1 GE"),
    "Verzerrte Antworten (b = 0,5)": _preset(m=100, e=0.0, b=0.5),
    "Großer Einsatz (X = 400)": _preset(X=400, e=0.0),
    "Zweiter Fall (größerer Vorsprung)": _preset(fall="Zweiter Fall (größerer Vorsprung)", rho0=142.25, e=0.0),
}
PRESET_HELP = {
    STANDARD_PRESET: "Kapazitätsfall, Person mit ρ0 = 500 GE (rund 0,9 ρ*), Rauschen 2 GE, eine Frage, Antwortfehler +0,3 GE: die Wahl kippt von K zu G.",
    "Von Hand (Brüche, r = 1/2)": "Die Person des Handbeispiels (ρ0 = 25/ln 2 = 36,07 GE), ohne Antwortfehler; die Brüche stehen im ersten Experiment.",
    "Person weit von der Schwelle (0,5 ρ*)": "ρ0 = 277,9 GE: die Antwort liegt 2,2 GE unter der Schwelle, das Rauschen kippt die Wahl seltener.",
    "Gerundete Antwort (h = 1)": "Person bei 520 GE, kein Rauschen, Antwort auf ganze GE gerundet: die Wahl ist falsch, ohne dass es Rauschen gibt.",
    "Verzerrte Antworten (b = 0,5)": "Verschiebung der Antwort um +0,5 GE und 100 Fragen: Wiederholen mittelt das Rauschen, nicht die Verschiebung.",
    "Großer Einsatz (X = 400)": "Lotterie 0 oder 400 GE statt 0 oder 100: bei gleichem absolutem Rauschen reagiert die Antwort stärker auf ρ.",
    "Zweiter Fall (größerer Vorsprung)": "G zahlt +200 oder -50: das Schwellen-ρ* liegt bei 158 GE, die Person bei 0,9 ρ*.",
}
