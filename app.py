"""Nutzen erheben: eine Frage, eine Antwort, eine Entscheidung - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Eine Risikotoleranz wird nicht gelesen, sondern aus einer Antwort auf eine Lotterie-Frage geschätzt; die Wahl zwischen zwei Plänen hängt an einer Schwelle
der Antwort. Die Demo zeigt, wie oft Antwortrauschen, Verzerrung und Rundung diese Wahl ändern (Kapazitätsfall, ausgedachte Zahlen).

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

import nue_constants as C
import nue_evaluation as ev
import nue_scenario as S
import nue_utility as U
from nue_layout import dunkles_design, kopf_css
from nue_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from nue_visualization import (
    build_answer_curve,
    build_flip_curve,
    build_flip_loss,
    build_m_curves,
    build_rho_hist,
    build_sensitivity,
    build_smax,
    build_stake_flip,
    build_utility_curves,
)

st.set_page_config(page_title="Nutzen erheben – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _exp1(s):
    return ev.exp1(s)


@st.cache_data(show_spinner=False)
def _exp2(s):
    return ev.exp2(s)


@st.cache_data(show_spinner=False)
def _exp3(s):
    return ev.exp3(s)


@st.cache_data(show_spinner=False)
def _exp4(s):
    return ev.exp4(s)


@st.cache_data(show_spinner=False)
def _exp5(s):
    return ev.exp5(s)


@st.cache_data(show_spinner=False)
def _kern3(s):
    return ev.kern3(s)


def _spalten_prozent(df: pd.DataFrame, namen) -> dict:
    return {n: st.column_config.NumberColumn(n, format="%.1f %%") for n in namen}


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in nue_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Nutzen erheben: eine Frage, eine Antwort, eine Entscheidung")
st.markdown(
    """
Wie risikofreudig ist jemand? Man fragt: „Lotterie 0 oder X GE mit je 1/2 gegen einen sicheren Betrag: bei welchem Betrag sind Sie indifferent?“ und liest aus der **Antwort**
die **Risikotoleranz ρ** ab. Die Wahl zwischen einem riskanten Plan G und einem sicheren Plan K hängt an einer **Schwelle der Antwort**; liegt eine Person nahe daran,
entscheidet das **Rauschen** der Antwort, nicht die Rechnung. Diese Demo misst im ausgedachten Kapazitätsfall, wie oft Rauschen, systematische **Verzerrung** und **Rundung** die Wahl ändern, und
was gegen welchen Fehler hilft.

Weiter unten: **❓ Kernfragen**, vier Experimente (**🔬 Experiment 2 bis 5**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/eine-frage-eine-entscheidung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Wie vorsichtig ist jemand? Man fragt nach einem Münzwurf: Welchen sicheren Betrag nähmen Sie genauso gern wie die Chance auf einen Gewinn oder nichts? Aus der Antwort folgt, welcher von zwei Plänen besser zu der Person passt, einer mit Wagnis oder ein sicherer. Es gibt eine Antwort, an der die Empfehlung umschlägt. Liegt jemand nahe daran, genügt eine kleine Ungenauigkeit, und die Wahl ist falsch. Mehr Fragen helfen gegen zufälliges Schwanken, nicht gegen eine Schieflage in eine Richtung. Höhere Beträge machen die Antwort empfindlicher. Wie viel das hilft, hängt davon ab, ob die Schwankung mitwächst, und setzt voraus, dass die Person gleich vorsichtig bleibt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/eine-frage-eine-entscheidung-erklaert.html)
        """
    )
# erklaerseite:einfach:end
st.info(
    "Die Auszahlungen des Kapazitätsfalls sind ausgedacht; das Beispiel ist ein Modell, kein Fall. **Rauschen, Verzerrung und Rundung der Antworten sind Annahmen des Modells, "
    "keine Messung an Menschen**: Die Größe echter Erhebungsfehler ist hier nicht gemessen. Alle Aussagen gelten für den Kapazitätsfall mit Exponentialnutzen, Lotterie 0 oder X und normalem "
    "additivem Rauschen; Zähleinheit ist der Erhebungslauf (eine Person, m Fragen)."
)

with st.expander("So funktioniert das Erheben", expanded=True):
    st.markdown(
        """
1. **Frage:** Die Person nennt den sicheren Betrag, bei dem sie zwischen ihm und der Lotterie „0 oder X GE, je 1/2“ indifferent ist (ihr **Sicherheitsäquivalent**, die „Antwort“).
2. **Umkehrung:** Aus der Antwort folgt die Risikotoleranz ρ̂, weil die wahre Antwort mit ρ wächst: je risikofreudiger, desto höher der Betrag. Eine Antwort von X/2 oder mehr heißt ρ̂ unendlich (risikoneutral gelesen).
3. **Wahl:** Plan G (riskant, im Mittel besser) hat das größere Sicherheitsäquivalent genau dann, wenn ρ über der Schwelle ρ\\* liegt. Weil die Wahl in der Antwort monoton ist, vergleicht die Demo die Antwort mit der Schwelle CE\\*; ρ̂ dient der Anzeige.
4. **Fehler:** Antwort = wahre Antwort + Verzerrung b + Rauschen e. Die Wahl kippt, sobald die Antwort auf der anderen Seite der Schwelle landet.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Fall und Person**")
    fall = st.selectbox("Entscheidungsfall", C.FALL_OPTIONS, key="fall_select",
                        help="Kapazitätsfall: G = +200 oder −100 (je 1/2), K = sicher +30. Zweiter Fall: G = +200 oder −50, mit größerem Vorsprung und kleinerer Spanne von G, daher kleinerem ρ*.")
    case = S.CASES[fall]
    rho0 = st.slider("Risikotoleranz der Person ρ0 (GE)", *bounds("rho0_slider"), key="rho0_slider", step=C.RHO0_STEP, format="%.2f",
                     help="Die wahre Risikotoleranz der Person (Exponentialnutzen, in GE). Die Schwelle ρ* steht unter dem Regler.")
    rs = S.rho_star(case)
    st.caption(f"Schwelle ρ* = {rs:.1f} GE (G gewählt für ρ0 > ρ*); die Person liegt bei {rho0 / rs:.2f} ρ*.".replace(".", ","))
    st.markdown("**Frage und Antwort**")
    X = st.select_slider("Einsatz X der Lotterie (GE)", options=C.X_OPTIONS, key="x_select", help="Die Frage lautet: Lotterie 0 oder X GE, je 1/2, gegen einen sicheren Betrag.")
    s = st.slider("Rauschen s der Antwort (GE)", *bounds("s_slider"), key="s_slider", step=C.S_STEP, format="%.2f",
                  help="Standardabweichung des normalen, additiven Rauschens je Frage (Annahme des Modells).")
    m = st.select_slider("Zahl der Fragen m", options=C.M_OPTIONS, key="m_select", help="Die Antwort ist das Mittel aus m unabhängigen Wiederholungen der Frage.")
    st.markdown("**Simulation**")
    runs = st.select_slider("Erhebungsläufe", options=C.RUNS_OPTIONS, key="runs_select",
                            help="Zahl der simulierten Läufe (eine Person, m Fragen). Bei gerundeten Einzelantworten gilt höchstens 100 000 geteilt durch m.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)

def _settings() -> ev.Settings:
    """Alle Experimente rechnen aus einem Settings-Objekt; die Regler des Hauptbereichs stehen beim Experiment, ihr Wert liegt im Session State."""
    return ev.Settings(fall, float(rho0), int(X), float(s), int(m), int(runs), int(seed), float(st.session_state["e_slider"]), int(st.session_state["alpha_slider"]),
                       int(st.session_state["fenster_slider"]), float(st.session_state["b_slider"]), st.session_state["rund_select"])


# --- Ergebnis: Experiment 1 -----------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis – Experiment 1: eine Frage, eine Antwort, eine Wahl")
st.caption("Zuerst ein einzelner Erhebungslauf: Die Person antwortet, die Antwort trägt einen Fehler e, der Erheber wählt nach der Schwelle.")
st.slider("Antwortfehler e dieses Laufs (GE)", *bounds("e_slider"), key="e_slider", step=C.E_STEP, format="%.2f",
                  help="Ein einzelner Fehler der Antwort: wahre Antwort plus e. Das Rauschen s der Seitenleiste gilt für die Simulationen der Experimente 2 bis 5.")
cur = _settings()
d1 = _exp1(cur)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Schwelle ρ* (GE)", f"{d1['rho_star']:.1f}".replace(".", ","), delta=f"Person bei {d1['ratio']:.2f} ρ*".replace(".", ","), delta_color="off")
m2.metric("Schwelle der Antwort CE* (GE)", ev.fz(d1["ce_star"]), delta=f"wahre Antwort {ev.fz(d1['ce0'])}", delta_color="off")
m3.metric("Gemessene Antwort (GE)", ev.fz(d1["answer"]), delta=f"e = {ev.fs(d1['e'])} GE", delta_color="off")
m4.metric("Erhobenes ρ̂ (GE)", "unendlich" if d1["rho_hat"] == float("inf") else ev.fz(d1["rho_hat"], 1), delta=f"Wahl {d1['chosen']} (wahr: {d1['true_choice']})", delta_color="off")
c1, c2 = st.columns(2)
c1.plotly_chart(build_answer_curve(d1), width="stretch", key="chart_answer")
c2.plotly_chart(build_utility_curves(d1), width="stretch", key="chart_utility")
kind, text = ev.verdict_von_hand(d1)
getattr(st, kind)(text)
st.caption(
    f"Zwei verschiedene Abstände: ΔCE = {ev.fz(d1['dce'])} GE ist der Abstand der Antwort zur Schwelle (er bestimmt, ob die Wahl kippt); der Wertunterschied der beiden Pläne für die Person, "
    f"|CE_G − CE_K| = {ev.fz(d1['gap'])} GE, bestimmt den Verlust, wenn sie kippt."
)

with st.expander("🧮 Handbeispiel in Brüchen (Person mit r = 1/2)"):
    h = U.hand_example()
    st.markdown(
        f"""
Die Person hat r = e^(−25/ρ) = 1/2, also ρ = 25/ln 2 = {ev.fz(h['rho_25'])} GE. Mit dem Nutzen auf 0 bis 100 normiert, u(x) = (1 − r^(x/25))/(1 − r⁴), sind alle Werte Brüche
(das Preset „Von Hand“ stellt diese Person ein).

| Betrag x (GE) | 25 | 50 | 75 | 100 |
|---|---|---|---|---|
| Nutzen u(x) | {h['u25']} | {h['u50']} | {h['u75']} | 1 |

**Wahrscheinlichkeitsäquivalent** (zweite Frageart): „Sicher 50 GE ~ Lotterie (100 GE mit Wahrscheinlichkeit p, sonst 0)“ gibt p = u(50) = 1/(1 + r²) = {h['u50']}. Aus p folgt r² = 1/p − 1.
Antwortet dieselbe Person p = 3/4 statt {h['u50']}, folgt ρ̂ = 50/ln 3 = {ev.fz(h['rho_50_widerspruch'])} GE gegen {ev.fz(h['rho_25'])} GE aus der ersten Frage: **zwei Fragen widersprechen sich um
{ev.fz(h['widerspruch_prozent'], 0)} %**, ein Maß für das Rauschen. Das Sicherheitsäquivalent der Lotterie 0 oder 100 ist dieser Person {ev.fz(h['ce'])} GE (r^(CE/25) = {h['ce_exponent']}).
Rauschen und Verzerrung des Wahrscheinlichkeitsäquivalents sind nicht gemessen; die Experimente rechnen mit der Frage nach dem Sicherheitsäquivalent.
        """
    )

st.markdown("---")

# --- Kernfragen ----------------------------------------------------------------------------------------------------------------------------

d2 = _exp2(cur)
d3 = _exp3(cur)
st.markdown("## ❓ Kernfragen")
st.markdown("**1. Wie kommt man von einer Antwort zu einer Risikotoleranz, und wann hängt die Wahl daran?**")
kind, text = ev.verdict_kern1(d1)
getattr(st, kind)(text)
st.markdown("**2. Wie oft ändert Antwortrauschen die Wahl, und wie genau muss die Antwort sein?**")
kind, text = ev.verdict_kern2(d2, d3)
getattr(st, kind)(text)
st.markdown("**3. Was hilft: mehr Fragen, ein größerer Einsatz, genauere Antworten?**")
kind, text = ev.verdict_kern3(_kern3(cur))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie oft kippt die Entscheidung?")
st.caption("Person, Rauschen s, Zahl der Fragen m, Läufe und Zufalls-Seed stehen in der Seitenleiste. Kippanteil = Anteil der Erhebungsläufe, die anders wählen als die wahre Person (ohne Verzerrung und Rundung).")
kind, text = ev.verdict_kippen(d2)
getattr(st, kind)(text)
c1, c2 = st.columns(2)
c1.plotly_chart(build_flip_curve(d2), width="stretch", key="chart_flip")
c2.plotly_chart(build_rho_hist(d2), width="stretch", key="chart_hist")
sm = d2["summary"]
st.caption(
    f"Geschätzte Risikotoleranz ρ̂ im Verhältnis zu ρ0 (m = {d2['m']}): Median {ev.fz(sm['median_rel'])}, P10 {ev.fz(sm['p10_rel'])}, P90 {ev.fz(sm['p90_rel'])} "
    f"(unendlich heißt: mindestens 90 % der Läufe liegen auf oder unter dem Wert, der Rest bei ρ̂ unendlich), Anteil ρ̂ = unendlich {ev.pc(sm['inf_share'])} "
    f"(Formel {ev.pc(d2['inf_formula'])})."
)
df2 = pd.DataFrame([
    {"ρ0/ρ*": r["ratio"], "ρ0 (GE)": r["rho0"], "wahre Antwort (GE)": r["answer"], "ΔCE (GE)": r["dce"], "Kippen Formel": 100 * r["flip"],
     f"Kippen simuliert ({d2['runs']} Läufe)": 100 * r["sim"], "Anteil ρ̂ unendlich": 100 * r["inf_share"]} for r in d2["rows"]])
st.dataframe(df2, hide_index=True, width="stretch", column_config={
    "ρ0/ρ*": st.column_config.NumberColumn(format="%.2f"), "ρ0 (GE)": st.column_config.NumberColumn(format="%.1f"),
    "wahre Antwort (GE)": st.column_config.NumberColumn(format="%.2f"), "ΔCE (GE)": st.column_config.NumberColumn(format="%.3f"),
    **_spalten_prozent(df2, ["Kippen Formel", f"Kippen simuliert ({d2['runs']} Läufe)", "Anteil ρ̂ unendlich"])})

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Wie genau muss die Antwort sein, und was kostet das Kippen?")
st.caption(
    "Mehrverlust heißt hier: Verlust im Sicherheitsäquivalent der wahren Person gegen die für sie beste Wahl, also ex-post-Mehrkosten gegen ein Orakel, nicht das Savage-Regret. "
    "Er ist Kippanteil mal Wertunterschied |CE_G − CE_K| der beiden Pläne."
)
cc1, cc2 = st.columns(2)
cc1.slider("Höchster Anteil Kippen (%)", *bounds("alpha_slider"), key="alpha_slider", step=1, help="Wie viel Kippen noch hinnehmbar ist; daraus folgt das höchste Rauschen s_max.")
cc2.slider("Fenster um ρ* (± %)", *bounds("fenster_slider"), key="fenster_slider", step=C.FENSTER_STEP, help="Personen innerhalb des Fensters sind der Schwelle zu nah, als dass eine Antwort sie sicher trennt.")
cur = _settings()
d3 = _exp3(cur)
kind, text = ev.verdict_genauigkeit(d3)
getattr(st, kind)(text)
c1, c2 = st.columns(2)
c1.plotly_chart(build_smax(d3), width="stretch", key="chart_smax")
c2.plotly_chart(build_flip_loss(d3), width="stretch", key="chart_flip_loss")
df3 = pd.DataFrame([
    {"ρ0/ρ*": r["ratio"], "ΔCE (GE)": r["dce"], "Kippen": 100 * r["flip"], "Wertunterschied CE_G − CE_K (GE)": r["gap"], "Mehrverlust (GE)": r["loss"],
     "höchstes s (GE)": r["s_max"]} for r in d3["rows"]])
st.dataframe(df3, hide_index=True, width="stretch", column_config={
    "ρ0/ρ*": st.column_config.NumberColumn(format="%.2f"), "ΔCE (GE)": st.column_config.NumberColumn(format="%.3f"),
    "Kippen": st.column_config.NumberColumn(format="%.1f %%"), "Wertunterschied CE_G − CE_K (GE)": st.column_config.NumberColumn(format="%.2f"),
    "Mehrverlust (GE)": st.column_config.NumberColumn(format="%.2f"), "höchstes s (GE)": st.column_config.NumberColumn(format="%.3f")})
bridge = d3["evpi"]
st.markdown(
    f"**Brücke zur Informationsbewertung:** Die Zahlungsbereitschaft für vollkommene Information, EVPI (Sicherheitsäquivalent), beträgt für die wahre Person {ev.fz(bridge['wahr'])} GE. "
    f"Gerechnet an der geschätzten Risikotoleranz ρ̂ ({d3['runs']} Läufe, Zufalls-Seed {d3['seed']}) liegt sie im Median bei {ev.fz(bridge['median'])} GE (P10 {ev.fz(bridge['p10'])}, "
    f"P90 {ev.fz(bridge['p90'])}); in {ev.pc(bridge['off10'])} der Läufe weicht der aus ρ̂ gerechnete EVPI-Wert um mehr als 10 % vom wahren Wert ab. "
    "Der Wert steht in GE und nicht als Anteil. Wie sich EVPI mit der Risikotoleranz verändert, zeigt die Nachbar-Demo "
    "[information-risikoaversion-demo](https://github.com/sebastian-hanisch/information-risikoaversion-demo); mit erhobenem ρ̂ ist jede solche Aussage eine über eine Streuung."
)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Welcher Einsatz?")
st.caption("Je größer der Einsatz X, desto stärker reagiert die Antwort auf ρ. Der Gewinn ist groß, wenn das Rauschen nicht mit X wächst, und deutlich kleiner, wenn es mitwächst. „Relativ“ heißt: s·X/100 GE (bei X = 100 gleich dem absoluten s).")
d4 = _exp4(cur)
kind, text = ev.verdict_einsatz(d4)
getattr(st, kind)(text)
c1, c2 = st.columns(2)
c1.plotly_chart(build_sensitivity(d4), width="stretch", key="chart_sens")
c2.plotly_chart(build_stake_flip(d4), width="stretch", key="chart_stake")
df4 = pd.DataFrame([
    {"X (GE)": r["X"], "g (GE je GE)": r["g"], "SD ρ̂ absolut (GE)": r["sd_abs"], "SD ρ̂ relativ (GE)": r["sd_rel"], "Kippen abs. 0,9 ρ*": 100 * r["abs_0.9"],
     "Kippen abs. 1,1 ρ*": 100 * r["abs_1.1"], "Kippen rel. 0,9 ρ*": 100 * r["rel_0.9"], "Kippen rel. 1,1 ρ*": 100 * r["rel_1.1"], "Anteil ρ̂ unendlich (abs.)": 100 * r["inf_abs"]}
    for r in d4["rows"]])
st.dataframe(df4, hide_index=True, width="stretch", column_config={
    "X (GE)": st.column_config.NumberColumn(format="%d"), "g (GE je GE)": st.column_config.NumberColumn(format="%.5f"),
    "SD ρ̂ absolut (GE)": st.column_config.NumberColumn(format="%.1f"), "SD ρ̂ relativ (GE)": st.column_config.NumberColumn(format="%.1f"),
    **_spalten_prozent(df4, ["Kippen abs. 0,9 ρ*", "Kippen abs. 1,1 ρ*", "Kippen rel. 0,9 ρ*", "Kippen rel. 1,1 ρ*", "Anteil ρ̂ unendlich (abs.)"])})
st.caption(
    "Die Standardabweichung von ρ̂ folgt der Delta-Methode s/g und ist nur eine Größenordnung: Sie verlangt kleines Rauschen und versagt, wo Antworten über X/2 fallen "
    f"(Spalte „Anteil ρ̂ unendlich“; bei X = 100 sind es {ev.pc(d4['rows'][1]['inf_abs'], 0)} der Antworten der Person bei ρ*)."
)

st.markdown("---")

# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Die Falle – Wiederholen, Verzerrung, Runden")
st.caption("Verzerrung b ist eine systematische Verschiebung der Antwort (Annahme; die Richtung b > 0 steht für ein Verfahren mit risikofreudigeren Antworten, eine Größe übernimmt die Demo aus keiner Quelle).")
cc1, cc2 = st.columns(2)
cc1.slider("Verzerrung b der Antwort (GE)", *bounds("b_slider"), key="b_slider", step=C.B_STEP, format="%.2f", help="Systematische Verschiebung aller Antworten um b GE; Wiederholen mittelt sie nicht weg.")
cc2.selectbox("Rundung der Antwort", list(C.ROUND_OPTIONS), key="rund_select",
              help="Auf Vielfache von h gerundet (.5 nach oben): entweder das Mittel der m Antworten oder jede Antwort einzeln vor dem Mitteln.")
cur = _settings()
d5 = _exp5(cur)
kind, text = ev.verdict_falle(d5)
getattr(st, kind)(text)
st.plotly_chart(build_m_curves(d5), width="stretch", key="chart_m")
band = d5["band"]
st.markdown(
    f"- **Verzerrungsgrenze:** Ab einer Verschiebung von {ev.fz(d5['bias_limit'], 3)} GE ({ev.fz(d5['bias_limit_pct'])} % der Antwort) kippt die Wahl dieser Person ohne jedes Rauschen.\n"
    + (f"- **Rundung:** Die Schwelle verschiebt sich um {ev.fs(d5['shift'], 3)} GE (höchstens h/2 = {ev.fz(d5['h'] / 2, 2)} GE); ohne Rauschen wählen Personen von {ev.fz(band[0], 1)} bis "
       f"{ev.fz(band[1], 1)} GE falsch.\n" if band else "- **Rundung:** keine gewählt.\n")
    + f"- **Simulation** mit den gewählten Einstellungen: {ev.pc(d5['flip_now'])} der {d5['runs']} Läufe wählen anders (Formel{' bzw. Gitternäherung' if d5['mode'] == 'jede' and d5['h'] > 0 else ''} "
    f"{ev.pc(d5['formula_now'])}); Standardfehler {ev.pc(d5['flip_now_se'], 2)}."
)

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Rauschen normal, additiv, je Frage unabhängig** | Wiederholte Fragen derselben Person sind in der Wirklichkeit korreliert; dann gilt s/√m nicht. Nicht gemessen. | Quellen zur Erhebung (siehe README) |
| **Exponentialnutzen auf dem Zuwachs** | Bei vermögensabhängigem Nutzen (Potenznutzen) hängt die Schwelle vom Vermögen ab. Nicht gemessen. | [risiko-aequivalent-demo](https://github.com/sebastian-hanisch/risiko-aequivalent-demo) |
| **Die Person folgt dem Erwartungsnutzen** | Die Erhebung unterstellt, was sie messen will; Wahlmuster wie das von Allais erklärt keine Nutzenfunktion. | [erwartungsnutzen-grenze-demo](https://github.com/sebastian-hanisch/erwartungsnutzen-grenze-demo) |
| **Dieselbe Risikotoleranz bei jedem Einsatz** | Zeigt jemand bei 800 GE eine andere Toleranz als bei 100 GE, nützt der große Einsatz nichts. Vorausgesetzt, nicht gemessen. | - |
| **Ein Fall, eine Lotterie (0 oder X, je 1/2)** | Andere Fälle und Lotterien: nur ρ* des zweiten Falls gerechnet, keine eigene Tabelle der Kippanteile dort. | - |
| **Fehlergröße, Verfahrensunterschiede** | Wie stark Verfahren (Sicherheits- gegen Wahrscheinlichkeitsäquivalent) auseinanderliegen, ist hier nicht gemessen; die Verzerrung ist ein Regler ohne Quellenzahl. | Gewichte (nicht Nutzen) erheben: Karte „Gewichte erheben“ bei den Mehrkriterien-Demos |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/eine-frage-eine-entscheidung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein riskanter Plan G, ein sicherer Plan K, eine Person mit unbekannter Risikotoleranz $\rho_0$ und eine Lotterie-Frage mit dem Einsatz $X$; gesucht ist, wie oft eine fehlerbehaftete Antwort die Wahl zwischen G und K ändert.

| Symbol | Bedeutung |
|---|---|
| $\rho_0$, $\rho^*$, $\hat\rho$ | Risikotoleranz der Person, Schwelle zwischen G und K, Schätzung aus der Antwort (GE) |
| $X$ | Einsatz der Frage „0 oder X, je 1/2“ (GE) |
| $\mathrm{CE}_{\mathrm{wahr}}(\rho)$, $\mathrm{CE}^*$ | wahre Antwort bei Risikotoleranz $\rho$; Antwort an der Schwelle |
| $\Delta\mathrm{CE}$ | Abstand der wahren Antwort zur Schwelle (GE) |
| $s$, $m$ | Streuung des Rauschens je Frage (GE); Zahl der Fragen |
| $b$, $h$ | Verzerrung aller Antworten; Rundungsschritt (GE) |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/eine-frage-eine-entscheidung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind zwei Pläne (G riskant, K sicher), eine Person mit unbekannter Risikotoleranz $\rho_0$ und eine Erhebungsfrage. Gefragt ist, wie oft eine fehlerbehaftete
Antwort die Wahl zwischen G und K ändert. Alle Beträge stehen in Geldeinheiten (GE); die Fehlermodelle sind Annahmen dieser Demo.

| Symbol | Bedeutung |
|---|---|
| $\rho$, $\rho_0$, $\rho^*$, $\hat\rho$ | Risikotoleranz in GE; wahre Person; Schwelle, an der G und K gleich gut sind; aus der Antwort geschätzt |
| $X$ | Einsatz der Erhebungslotterie „0 oder $X$, je $1/2$“ |
| $\mathrm{CE}_{\mathrm{wahr}}(\rho)$ | wahre Antwort (Sicherheitsäquivalent der Lotterie) bei Risikotoleranz $\rho$ |
| $\mathrm{CE}^*$ | Schwelle der Antwort, $\mathrm{CE}_{\mathrm{wahr}}(\rho^*)$ |
| $\Delta\mathrm{CE}$ | Abstand der wahren Antwort zur Schwelle, $\lvert\mathrm{CE}_{\mathrm{wahr}}(\rho_0)-\mathrm{CE}^*\rvert$ |
| $s$, $m$ | Streuung des Rauschens je Frage (GE); Zahl der Fragen |
| $b$, $h$ | systematische Verzerrung (GE); Rundungsschritt (GE) |
| $\Phi$ | Verteilungsfunktion der Standardnormalverteilung |
| $g$ | Empfindlichkeit $\mathrm{d}\,\mathrm{CE}/\mathrm{d}\rho$ der Antwort |

**Nutzen und Sicherheitsäquivalent.** Exponentialnutzen auf dem Zuwachs $x$ (Konvention: $\rho$ in GE, nicht $\gamma = 1/\rho$ je Euro):

$$u(x) = 1 - e^{-x/\rho}, \qquad \mathrm{CE} = -\rho \ln \mathbb{E}\!\left[e^{-X_{\mathrm{Zufall}}/\rho}\right].$$

Für die Erhebungslotterie gilt

$$\mathrm{CE}_{\mathrm{wahr}}(\rho) = -\rho \ln\frac{1 + e^{-X/\rho}}{2},$$

wachsend in $\rho$, mit Grenzwerten $0$ ($\rho\to 0$) und $X/2$ ($\rho\to\infty$). Plan G hat das größere Sicherheitsäquivalent als K genau dann, wenn $\rho > \rho^*$ mit $\mathrm{CE}_G(\rho^*) = K$
(gegen eine sichere Alternative eine einzelne Zahl).

**Antwort und Entscheidung.** Die gemessene Antwort ist der Mittelwert von $m$ Antworten $a_j = \mathrm{CE}_{\mathrm{wahr}}(\rho_0) + b + e_j$ mit $e_j \sim \mathcal{N}(0, s^2)$ unabhängig. Die Schätzung
$\hat\rho$ ist die Umkehrung von $\mathrm{CE}_{\mathrm{wahr}}$ an der Antwort (Antwort $\ge X/2$ gibt $\hat\rho = \infty$). Weil $\mathrm{CE}_{\mathrm{wahr}}$ in $\rho$ wächst, wählt der Erheber

$$G \iff a > \mathrm{CE}^* = \mathrm{CE}_{\mathrm{wahr}}(\rho^*) \quad (\text{bei Gleichstand } K).$$

**Kippanteil.** Mit $\bar a \sim \mathcal{N}\big(\mathrm{CE}_{\mathrm{wahr}}(\rho_0) + b,\; s^2/m\big)$ ist der Anteil der Läufe, die anders wählen als die wahre Person (für eine Person mit wahrer Wahl K):

$$P_{\mathrm{kipp}} = \Phi\!\left(\frac{\mathrm{CE}_{\mathrm{wahr}}(\rho_0) + b - \mathrm{CE}^*}{s/\sqrt{m}}\right), \qquad b = 0:\; P_{\mathrm{kipp}} = \Phi\!\left(-\frac{\Delta\mathrm{CE}}{s/\sqrt{m}}\right).$$

Für wahre Wahl G ist es $1 - P$ mit demselben Argument. Bei $\rho_0 = \rho^*$ ohne Verzerrung ist er $1/2$.

**Rauschen und Fragen für höchstens den Anteil $\alpha$.** Mit $z_{1-\alpha}$ als Quantil der Standardnormalverteilung:

$$s_{\max} = \frac{\Delta\mathrm{CE}\,\sqrt{m}}{z_{1-\alpha}}, \qquad m_{\min} = \left\lceil \left(\frac{z_{1-\alpha}\, s}{\Delta\mathrm{CE}}\right)^{2} \right\rceil \quad (b = 0).$$

**Verzerrung.** Für $m\to\infty$ ist $P_{\mathrm{kipp}} \to 0$, wenn die Verschiebung die Schwelle nicht erreicht, und $\to 1$, wenn sie sie überschreitet; die Verzerrungsgrenze ist $\Delta\mathrm{CE}$.

**Rundung.** Auf Vielfache von $h$ gerundet (.5 nach oben) liegt die gerundete Antwort über $\mathrm{CE}^*$ genau dann, wenn die rohe Antwort mindestens $a_{\min} - h/2$ beträgt, mit
$a_{\min}$ als kleinstem Vielfachen von $h$ über $\mathrm{CE}^*$: eine Verschiebung der Schwelle um höchstens $h/2$. Wird jede der $m$ Antworten einzeln gerundet, ist das Gitter $h/m$ und die
Varianz wächst um $h^2/12$ je Antwort (Näherung).

**Empfindlichkeit und Einsatz.** Mit $z = X/\rho$ und $f(z) = -\ln\frac{1+e^{-z}}{2}$:

$$g(z) = \frac{\mathrm{d}\,\mathrm{CE}}{\mathrm{d}\rho} = f(z) - \frac{z}{1+e^{z}}, \qquad \mathrm{SD}(\hat\rho) \approx \frac{s}{g} \quad (\text{Delta-Methode, nur Größenordnung}).$$

$g$ wächst in $z$ mit dem Grenzwert $\ln 2$.

**Mehrverlust.** Kippanteil mal Wertunterschied der Pläne, $P_{\mathrm{kipp}}\cdot\lvert\mathrm{CE}_G(\rho_0) - K\rvert$, in GE; gemessen am Sicherheitsäquivalent der wahren Person gegen ihre beste Wahl.

**Literatur.** Die Formeln sind Lehrbuchmathematik (Exponentialnutzen, Normalverteilung). Dass Erhebungsergebnisse vom Verfahren abhängen, berichten Bleichrodt, Pinto und Wakker (2001,
*Management Science* 47(11), [Fassung beim Autor](https://personal.eur.nl/bleichrodt/ms2001.pdf)), mit Verweis auf Hershey und Schoemaker (1985). Nach Bleichrodt u. a. ist auch die Frage nach dem
Sicherheitsäquivalent verzerrt (durch die Gewichtung von Wahrscheinlichkeiten); dass b = 0 unverzerrt ist, ist hier eine Annahme. Eine Größe übernimmt die Demo aus der Quelle nicht.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html)."
)

sync_query_params({
    "fall_select": fall, "rho0_slider": rho0, "x_select": int(X), "s_slider": s, "m_select": int(m), "runs_select": int(runs), "seed_input": int(seed),
    "e_slider": st.session_state["e_slider"], "alpha_slider": st.session_state["alpha_slider"], "fenster_slider": st.session_state["fenster_slider"],
    "b_slider": st.session_state["b_slider"], "rund_select": st.session_state["rund_select"],
})
