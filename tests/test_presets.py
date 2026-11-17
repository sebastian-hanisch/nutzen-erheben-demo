"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, je Preset die erwartete Verdikt-Zeile (ein Preset ohne Effekt meldet keinen Effekt)."""

import pytest

import nue_constants as C
import nue_evaluation as ev
import nue_presets as P
import nue_scenario as S


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds_and_options():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[C.STANDARD_PRESET]) == ev.Settings()
    assert all(P.SETTING_SPECS[state].default == C.BASE[key] for key, state in P.PRESET_KEYS.items())


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_preset_names_with_rho_values_agree_with_the_threshold():
    """Die Namen nennen Vielfache von rho*: 0,9 (rund 500 GE), 0,5 (277,9 GE), zweiter Fall 0,9 von 158,05 GE."""
    rs = S.rho_star(S.CASES["Kapazitätsfall"])
    assert C.PRESETS["Person weit von der Schwelle (0,5 ρ*)"]["rho0"] == pytest.approx(0.5 * rs, abs=0.01)
    assert C.PRESETS[C.STANDARD_PRESET]["rho0"] / rs == pytest.approx(0.9, abs=0.002)
    case2 = S.CASES["Zweiter Fall (größerer Vorsprung)"]
    assert C.PRESETS["Zweiter Fall (größerer Vorsprung)"]["rho0"] == pytest.approx(0.9 * S.rho_star(case2), abs=0.01)
    assert C.PRESETS["Von Hand (Brüche, r = 1/2)"]["rho0"] == pytest.approx(36.0674, abs=0.01)


def test_von_hand_preset_reports_no_effect_it_does_not_have():
    st = ev.Settings(**C.PRESETS["Von Hand (Brüche, r = 1/2)"])
    kind, text = ev.verdict_von_hand(ev.exp1(st))
    assert kind == "success" and "bleibt die Wahl K" in text


def test_default_preset_reports_the_flip_by_the_error():
    kind, text = ev.verdict_von_hand(ev.exp1(ev.Settings()))
    assert kind == "warning" and "wählt der Erheber G statt K" in text


def test_rounding_preset_reports_wrong_choice_without_noise():
    st = ev.Settings(**C.PRESETS["Gerundete Antwort (h = 1)"])
    d = ev.exp5(st)
    assert d["flip_now"] == 1.0 and st.s == 0.0 and d["band"][0] == pytest.approx(499.17, abs=0.05)
    assert "von 499 bis 556 GE" in ev.verdict_falle(d)[1]


def test_bias_preset_grows_with_m():
    d = ev.exp5(ev.Settings(**C.PRESETS["Verzerrte Antworten (b = 0,5)"]))
    assert d["biased_1"] < d["biased_100"] and d["plain_100"] < d["plain_1"]


def test_large_stake_preset_flips_less_than_the_standard():
    a = ev.exp2(ev.Settings(**C.PRESETS["Großer Einsatz (X = 400)"]))
    b = ev.exp2(ev.Settings(**C.PRESETS[C.STANDARD_PRESET]))
    assert a["flip_formula"] < b["flip_formula"]
