"""Verdikte an von Hand gesetzten Werten: jede Zahl im Text und jede Schwelle der Art steht hier (reine Funktionen, keine Simulation)."""

import math

import nue_evaluation as ev


def _d1(**over):
    d = {"rho0": 500.0, "X": 100.0, "ce0": 47.504, "ce_star": 47.754, "dce": 0.25, "e": 0.3, "answer": 47.804, "rho_hat": 568.5, "true_choice": "K", "chosen": "G",
         "gap": 2.17, "ratio": 0.9, "rho_star": 555.8}
    d.update(over)
    return d


def test_format_helpers():
    assert ev.fz(1.5) == "1,50" and ev.fz(-0.25) == "−0,25" and ev.fz(math.inf) == "unendlich"
    assert ev.fs(0.3) == "+0,30" and ev.fs(-0.3) == "−0,30"
    assert ev.pc(0.4503) == "45,0 %" and ev.pc(0.131, 0) == "13 %"


def test_von_hand_names_the_flip():
    kind, text = ev.verdict_von_hand(_d1())
    assert kind == "warning"
    assert "wahre Antwort 47,50 GE" in text and "Schwelle 47,75 GE" in text and "ΔCE = 0,25 GE" in text
    assert "Mit dem Fehler e = +0,30 GE wählt der Erheber G statt K." in text


def test_von_hand_without_effect_reports_no_effect_and_the_limit_for_true_k():
    kind, text = ev.verdict_von_hand(_d1(e=0.0, answer=47.504, chosen="K"))
    assert kind == "success" and "bleibt die Wahl K" in text and "wählt der Erheber" not in text
    assert "über +0,25 GE" in text


def test_von_hand_for_true_g_names_the_downward_limit():
    kind, text = ev.verdict_von_hand(_d1(true_choice="G", chosen="G", e=0.0, ce0=48.0, dce=0.246, rho0=600.0))
    assert kind == "success" and "bleibt die Wahl G" in text and "bei −0,25 GE oder darunter" in text
    kind, text = ev.verdict_von_hand(_d1(true_choice="G", chosen="K", e=-0.5))
    assert kind == "warning" and "wählt der Erheber K statt G" in text


def _d2(flip):
    return {"ratio": 0.9, "rho0": 500.0, "s": 2.0, "m": 1, "flip_formula": flip, "flip_sim": flip + 0.002, "runs": 20000, "seed": 15, "inf_formula": 0.106}


def test_kippen_thresholds_and_numbers():
    assert ev.verdict_kippen(_d2(0.45))[0] == "warning" and ev.verdict_kippen(_d2(0.20))[0] == "warning"      # 20 % gehört zur Warnung
    assert ev.verdict_kippen(_d2(0.1999))[0] == "info" and ev.verdict_kippen(_d2(0.0501))[0] == "info"
    assert ev.verdict_kippen(_d2(0.05))[0] == "success"
    text = ev.verdict_kippen(_d2(0.4503))[1]
    assert "0,90 ρ*" in text and "45,0 % der Erhebungsläufe" in text and "simuliert 45,2 % bei 20000 Läufen, Zufalls-Seed 15" in text and "11 % der Antworten" in text


def _d3():
    return {"alpha": 0.05, "window": 0.10, "s": 2.0, "m": 1, "span": 300.0, "ce_star": 47.754, "s_max_near": [0.151, 0.124], "loss_near": [0.97, 0.83], "loss_far": [2.49, 2.98]}


def test_genauigkeit_names_the_range_the_losses_and_the_span():
    kind, text = ev.verdict_genauigkeit(_d3())
    assert kind == "info"
    assert "höchstens 5 % Kippen bei ±10 % um ρ*" in text and "nur 0,12 bis 0,15 GE" in text and "0,26 bis 0,32 % der Antwort" in text
    assert "0,83 bis 0,97 GE" in text and "2,49 bis 2,98 GE" in text and "Spanne von G 300 GE" in text and "Savage" not in text


def test_kern_verdicts_use_their_numbers():
    d2 = _d2(0.45)
    assert "in 45,0 % der Erhebungsläufe" in ev.verdict_kern2(d2, _d3())[1] and "0,12 bis 0,15 GE" in ev.verdict_kern2(d2, _d3())[1]
    text = ev.verdict_kern1(_d1())[1]
    assert "über 47,75 GE" in text and "ρ* = 555,8 GE" in text and "wahr 47,50 GE" in text and "ρ̂ = 568,5 GE" in text
    k = {"s": 2.0, "m": 1, "X": 100.0, "base": 0.45, "m100": 0.106, "x400": 0.031, "s_tenth": 0.106, "bias_m100": 0.894}
    text = ev.verdict_kern3(k)[1]
    assert "X = 100 GE: 45,0 %" in text and "Mit 100 Fragen: 10,6 %" in text and "Einsatz 400 GE (absolutes Rauschen): 3,1 %" in text and "s = 0,200 GE): 10,6 %" in text
    assert "bringen 100 Fragen 89,4 %" in text


def test_einsatz_names_both_noise_kinds():
    rows = [{"X": x, "abs_0.9": a, "rel_0.9": r} for x, a, r in ((100, 0.451, 0.451), (400, 0.031, 0.321), (800, 0.0, 0.221))]
    kind, text = ev.verdict_einsatz({"rows": rows, "s": 2.0})
    assert kind == "info"
    assert "Kippen 45,1 % bei X = 100, 3,1 % bei X = 400, 0,0 % bei X = 800" in text
    assert "45,1 %, 32,1 %, 22,1 %" in text and "bei absolutem Rauschen groß und bei mitwachsendem Rauschen deutlich kleiner" in text and "800 GE dieselbe Risikotoleranz" in text


def _d5(**over):
    d = {"ratio": 0.9, "rho0": 500.2, "s": 2.0, "b": 0.0, "m5": 175, "plain_1": 0.4505, "plain_100": 0.1068, "biased_1": 0.55, "biased_100": 0.8955, "band": None, "h": 0.0,
         "mode": "mittel", "shift": 0.0}
    d.update(over)
    return d


def test_falle_without_bias_and_rounding_is_an_info_with_the_question_count():
    kind, text = ev.verdict_falle(_d5())
    assert kind == "info" and "mit 175 Fragen auf höchstens 5 % (von 45 % bei m = 1)" in text and text.endswith("Wiederholen mittelt das Rauschen, nicht die Verschiebung.")


def test_falle_branches_without_noise_and_on_the_threshold():
    assert "bei einer Frage nur in 0 % der Läufe" in ev.verdict_falle(_d5(m5=1, plain_1=0.0))[1]
    assert "mit keiner Zahl von Fragen unter 50 %" in ev.verdict_falle(_d5(m5=math.inf, ratio=1.0))[1]


def test_falle_with_bias_names_both_directions():
    kind, text = ev.verdict_falle(_d5(b=0.5))
    assert kind == "warning" and "Mit b = +0,50 GE steigt das Kippen von 55 % (m = 1) auf 90 % (m = 100)" in text and "ohne Verzerrung wären es 45 % und 11 %" in text
    kind, text = ev.verdict_falle(_d5(b=-0.5, biased_1=0.04, biased_100=0.0))
    assert "sinkt das Kippen von 4 % (m = 1) auf 0 % (m = 100)" in text


def test_falle_with_rounding_names_shift_and_band():
    kind, text = ev.verdict_falle(_d5(band=(499.2, 555.8, "K gewählt als G"), h=1.0, mode="mittel", shift=-0.254))
    assert kind == "warning" and "Wird das Mittel auf 1,0 GE gerundet" in text and "−0,254 GE" in text and "von 499 bis 556 GE wählen auch ohne Rauschen falsch" in text
    text = ev.verdict_falle(_d5(band=(499.2, 555.8, "x"), h=5.0, mode="jede", shift=-0.254))[1]
    assert "Wird jede einzelne Antwort auf 5,0 GE gerundet" in text
