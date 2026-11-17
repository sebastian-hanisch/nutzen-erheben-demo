"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import nue_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "fall_select": SettingSpec("fall", str, C.DEFAULT_FALL, options=C.FALL_OPTIONS),
    "rho0_slider": SettingSpec("rho0", float, C.DEFAULT_RHO0, C.RHO0_MIN, C.RHO0_MAX, C.RHO0_STEP),
    "x_select": SettingSpec("x", int, C.DEFAULT_X, options=C.X_OPTIONS),
    "s_slider": SettingSpec("s", float, C.DEFAULT_S, C.S_MIN, C.S_MAX, C.S_STEP),
    "m_select": SettingSpec("m", int, C.DEFAULT_M, options=C.M_OPTIONS),
    "runs_select": SettingSpec("runs", int, C.DEFAULT_RUNS, options=C.RUNS_OPTIONS),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX, 1),
    "e_slider": SettingSpec("e", float, C.DEFAULT_E, C.E_MIN, C.E_MAX, C.E_STEP),
    "alpha_slider": SettingSpec("alpha", int, C.DEFAULT_ALPHA, C.ALPHA_MIN, C.ALPHA_MAX, 1),
    "fenster_slider": SettingSpec("fenster", int, C.DEFAULT_FENSTER, C.FENSTER_MIN, C.FENSTER_MAX, C.FENSTER_STEP),
    "b_slider": SettingSpec("b", float, C.DEFAULT_B, C.B_MIN, C.B_MAX, C.B_STEP),
    "rund_select": SettingSpec("rund", str, C.DEFAULT_ROUND, options=tuple(C.ROUND_OPTIONS)),
}
PRESET_KEYS = {
    "fall": "fall_select", "rho0": "rho0_slider", "X": "x_select", "s": "s_slider", "m": "m_select", "runs": "runs_select", "seed": "seed_input",
    "e": "e_slider", "alpha": "alpha_slider", "fenster": "fenster_slider", "b": "b_slider", "rund": "rund_select",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def _snap(spec: SettingSpec, value):
    """Wert auf die Reglergrenzen begrenzen und auf das Raster einrasten; None, wenn er nicht passt."""
    if spec.options is not None:
        if spec.caster is str:
            return value if value in spec.options else None
        return min(spec.options, key=lambda o: abs(o - value))
    value = min(spec.hi, max(spec.lo, value))
    if spec.step:
        value = spec.lo + round((value - spec.lo) / spec.step) * spec.step
        value = min(spec.hi, max(spec.lo, value))
    return spec.caster(round(value, 6)) if spec.caster is float else spec.caster(value)


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt und eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = _snap(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError):
                continue
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def _gleich(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            _gleich(st.session_state.get(state_key, spec.default), preset.get(preset_key_of.get(state_key), spec.default))
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
