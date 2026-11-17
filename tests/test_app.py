"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_select_sliders_and_selectboxes_at_their_extreme_options_do_not_raise():
    probe = _fresh_app()
    for widget in list(probe.select_slider) + list(probe.selectbox):
        for option in (widget.options[0], widget.options[-1]):
            at = _fresh_app()
            target = next(w for w in list(at.select_slider) + list(at.selectbox) if w.key == widget.key)
            target.set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (widget.key, option, [str(e) for e in at.exception])


def test_worst_case_of_the_live_computation_finishes():
    """Höchste Rechenlast: 1000 Fragen, 40000 Läufe, jede Antwort einzeln gerundet (Läufe werden auf 100 000 / m begrenzt); geprüft wird nur, dass es ohne Fehler durchläuft."""
    at = _fresh_app()
    at.select_slider(key="m_select").set_value(1000)
    at.select_slider(key="runs_select").set_value(40000)
    at.selectbox(key="rund_select").set_value("jede Antwort auf 0,5 GE")
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
