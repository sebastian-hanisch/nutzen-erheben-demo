"""Plotly-Abbildungen (alle Achsen fest, fixedrange, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

import math

import numpy as np
import plotly.graph_objects as go

import nue_constants as C
import nue_utility as U


def _layout(fig: go.Figure, xtitle: str, ytitle: str, height: int = 380, xlog: bool = False, xrange=None, yrange=None, y2: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=55, r=55 if y2 else 20, t=30, b=60), legend=dict(orientation="h", y=-0.28, x=0),
        xaxis=dict(title=xtitle, fixedrange=True, type="log" if xlog else "linear", range=xrange),
        yaxis=dict(title=ytitle, fixedrange=True, range=yrange),
    )
    if y2:
        fig.update_layout(yaxis2=dict(title=y2, overlaying="y", side="right", fixedrange=True, showgrid=False))
    return fig


def _logrange(lo: float, hi: float):
    return [math.log10(lo), math.log10(hi)]


def build_answer_curve(d: dict) -> go.Figure:
    """Experiment 1: wahre Antwort als Funktion der Risikotoleranz, Schwelle, Person und gemessene Antwort."""
    X = d["X"]
    rho = np.geomspace(C.RHO0_MIN, C.RHO0_MAX, 200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rho, y=U.ce_lottery(rho, X), mode="lines", name="wahre Antwort CE_wahr(ρ)", line=dict(color=C.COLOR_TRUE)))
    fig.add_hline(y=d["ce_star"], line=dict(color=C.COLOR_THRESHOLD, dash="dash"), annotation_text="Schwelle CE*", annotation_position="top left")
    fig.add_vline(x=d["rho_star"], line=dict(color=C.COLOR_THRESHOLD, dash="dot"))
    fig.add_trace(go.Scatter(x=[d["rho0"]], y=[d["ce0"]], mode="markers", name="Person (wahre Antwort)", marker=dict(size=12, color=C.COLOR_TRUE)))
    rh = d["rho_hat"]
    x_hat = C.RHO0_MAX if math.isinf(rh) else max(C.RHO0_MIN, min(C.RHO0_MAX, rh))
    fig.add_trace(go.Scatter(x=[x_hat], y=[d["answer"]], mode="markers", name="gemessene Antwort (ρ̂ am Rand, wenn unendlich oder außerhalb)",
                             marker=dict(size=12, color=C.COLOR_ANSWER, symbol="diamond")))
    lo = min(-0.05 * X, d["answer"] - 0.03 * X)
    hi = max(0.55 * X, d["answer"] + 0.03 * X)
    return _layout(fig, "Risikotoleranz ρ (GE, logarithmisch)", "Antwort (GE)", xlog=True, xrange=_logrange(C.RHO0_MIN, C.RHO0_MAX), yrange=[lo, hi])


def build_utility_curves(d: dict) -> go.Figure:
    """Experiment 1: Nutzenkurve der Person gegen die aus der Antwort erhobene (auf 0 bis 1 normiert)."""
    X = d["X"]
    x = np.linspace(0.0, X, 101)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=U.utility_curve(x, d["rho0"], X), mode="lines", name=f"Person (ρ0 = {d['rho0']:.1f} GE)", line=dict(color=C.COLOR_TRUE)))
    rh = d["rho_hat"]
    name = "erhoben (ρ̂ unendlich: linear)" if math.isinf(rh) else f"erhoben (ρ̂ = {rh:.1f} GE)"
    fig.add_trace(go.Scatter(x=x, y=U.utility_curve(x, rh, X), mode="lines", name=name, line=dict(color=C.COLOR_ANSWER, dash="dash")))
    return _layout(fig, "Zuwachs x (GE)", "Nutzen u(x), auf 0 bis 1 normiert", height=320, xrange=[0, X], yrange=[-0.02, 1.05])


def build_flip_curve(d: dict) -> go.Figure:
    """Experiment 2: Kippanteil gegen ρ0/ρ* (Formel) mit dem simulierten Punkt und seinem Band."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["ratio_grid"], y=100 * d["curve"], mode="lines", name="Formel Φ(−|ΔCE|/(s/√m))", line=dict(color=C.COLOR_TRUE)))
    fig.add_trace(go.Scatter(
        x=[d["ratio"]], y=[100 * d["flip_sim"]], mode="markers", name=f"simuliert ({d['runs']} Läufe, ±2 Standardfehler)",
        error_y=dict(type="constant", value=200 * d["flip_se"], visible=True), marker=dict(size=11, color=C.COLOR_OTHER)))
    fig.add_vline(x=1.0, line=dict(color=C.COLOR_THRESHOLD, dash="dot"), annotation_text="ρ*", annotation_position="top")
    return _layout(fig, "Person: ρ0 / ρ* (logarithmisch)", "Läufe mit anderer Wahl (%)", xlog=True, xrange=_logrange(0.3, 4.0), yrange=[-2, 55])


def build_rho_hist(d: dict) -> go.Figure:
    """Experiment 2: Verteilung der Schätzung ρ̂ (logarithmische Achse); unendliche Schätzungen stehen als Anteil im Titel der Achse."""
    s = d["summary"]
    rh = s["rho_hat"]
    fin = rh[np.isfinite(rh) & (rh > 0)]
    lg = np.clip(np.log10(fin), 1.0, 5.0) if len(fin) else np.array([])
    fig = go.Figure(go.Histogram(x=lg, xbins=dict(start=1.0, end=5.0, size=0.1), marker=dict(color=C.COLOR_ANSWER), name="ρ̂ (endlich)"))
    for name, val, col in (("ρ0", d["rho0"], C.COLOR_TRUE), ("Median", s["median"], C.COLOR_OTHER)):
        if math.isfinite(val) and val > 0:
            fig.add_vline(x=math.log10(val), line=dict(color=col, dash="dash"), annotation_text=name, annotation_position="top")
    fig.update_xaxes(tickvals=[1, 2, 3, 4, 5], ticktext=["10", "100", "1000", "10 000", "100 000"])
    fig = _layout(fig, f"Geschätzte Risikotoleranz ρ̂ (GE); {100 * s['inf_share']:.1f} % der Läufe liefern ρ̂ = unendlich (nicht gezeigt)".replace(".", ","),
                  "Läufe", xrange=[1.0, 5.0], height=320)
    fig.update_layout(showlegend=False)
    return fig


def build_smax(d: dict) -> go.Figure:
    """Experiment 3: größtes zulässiges Rauschen gegen ρ0/ρ*, mit dem Fenster um ρ*."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["ratio_grid"], y=d["s_max_curve"], mode="lines", name="s_max (GE)", line=dict(color=C.COLOR_TRUE)))
    w = d["window"]
    fig.add_vrect(x0=1 - w, x1=1 + w, fillcolor="rgba(192,57,43,0.12)", line_width=0)
    fig.add_trace(go.Scatter(x=[1 - w, 1 + w], y=d["s_max_near"], mode="markers+text", name="Fensterränder", text=[f"{v:.3f}".replace(".", ",") for v in d["s_max_near"]],
                             textposition="top center", marker=dict(size=10, color=C.COLOR_THRESHOLD)))
    fig.add_vline(x=1.0, line=dict(color=C.COLOR_THRESHOLD, dash="dot"))
    top = float(np.max(d["s_max_curve"])) * 1.1
    return _layout(fig, "Person: ρ0 / ρ* (logarithmisch)", f"höchstes Rauschen s (GE) für ≤ {100 * d['alpha']:.0f} % Kippen".replace(".", ","), xlog=True,
                   xrange=_logrange(0.3, 3.5), yrange=[0, top], height=340)


def build_flip_loss(d: dict) -> go.Figure:
    """Experiment 3: Kippanteil und Mehrverlust nebeneinander gegen ρ0/ρ*: nahe der Schwelle kippt die Wahl häufig und der einzelne Fehler ist billig, weit weg selten und teuer."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["ratio_grid"], y=100 * d["flip_curve"], mode="lines", name="Kippanteil (%)", line=dict(color=C.COLOR_TRUE)))
    fig.add_trace(go.Scatter(x=d["ratio_grid"], y=d["loss_curve"], mode="lines", name="Mehrverlust (GE, rechte Achse)", line=dict(color=C.COLOR_OTHER), yaxis="y2"))
    fig.add_vline(x=1.0, line=dict(color=C.COLOR_THRESHOLD, dash="dot"))
    top = max(float(np.max(d["loss_curve"])) * 1.15, 0.5)
    return _layout(fig, "Person: ρ0 / ρ* (logarithmisch)", "Läufe mit anderer Wahl (%)", xlog=True, xrange=_logrange(0.3, 3.5), yrange=[0, 55], height=340,
                   y2="Mehrverlust (GE)").update_layout(yaxis2=dict(range=[0, top], title="Mehrverlust (GE)", overlaying="y", side="right", fixedrange=True, showgrid=False))


def build_sensitivity(d: dict) -> go.Figure:
    """Experiment 4: Empfindlichkeit g(X/ρ*) der Antwort auf die Risikotoleranz gegen den Einsatz X."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["x_grid"], y=d["g_curve"], mode="lines", name="g(X/ρ*) in GE je GE", line=dict(color=C.COLOR_TRUE)))
    fig.add_trace(go.Scatter(x=[r["X"] for r in d["rows"]], y=[r["g"] for r in d["rows"]], mode="markers", name="Einsätze der Tabelle", marker=dict(size=9, color=C.COLOR_OTHER)))
    fig.add_trace(go.Scatter(x=[d["X"]], y=[d["g_now"]], mode="markers", name="gewählter Einsatz", marker=dict(size=13, color=C.COLOR_THRESHOLD, symbol="diamond")))
    return _layout(fig, "Einsatz X der Lotterie (GE, logarithmisch)", "g (GE je GE)", xlog=True, xrange=_logrange(30, 1800), yrange=[0, 0.75], height=320)


def build_stake_flip(d: dict) -> go.Figure:
    """Experiment 4: Kippanteil gegen den Einsatz bei absolutem und bei mit dem Einsatz wachsendem Rauschen."""
    xs = [r["X"] for r in d["rows"]]
    fig = go.Figure()
    styles = (("abs_0.9", "absolut, 0,9 ρ*", C.COLOR_TRUE, "solid"), ("abs_1.1", "absolut, 1,1 ρ*", C.COLOR_TRUE, "dash"),
              ("rel_0.9", "relativ, 0,9 ρ*", C.COLOR_OTHER, "solid"), ("rel_1.1", "relativ, 1,1 ρ*", C.COLOR_OTHER, "dash"))
    for key, name, col, dash in styles:
        fig.add_trace(go.Scatter(x=xs, y=[100 * r[key] for r in d["rows"]], mode="lines+markers", name=name, line=dict(color=col, dash=dash)))
    return _layout(fig, "Einsatz X der Lotterie (GE, logarithmisch)", "Läufe mit anderer Wahl (%)", xlog=True, xrange=_logrange(40, 2000), yrange=[-2, 55], height=340)


def build_m_curves(d: dict) -> go.Figure:
    """Experiment 5: Kippanteil gegen die Zahl der Fragen m: ohne Fehler, mit Verzerrung, mit Rundung; gestrichelt der Grenzwert für m gegen unendlich."""
    fig = go.Figure()
    series = (("plain", "limit_plain", "ohne Verzerrung, ohne Rundung", C.COLOR_TRUE),
              ("biased", "limit_biased", f"mit Verzerrung b = {d['b']:.2f} GE".replace(".", ","), C.COLOR_THRESHOLD),
              ("rounded", "limit_rounded", "mit der gewählten Rundung", C.COLOR_OTHER))
    for key, lim, name, col in series:
        fig.add_trace(go.Scatter(x=d["ms"], y=[100 * v for v in d[key]], mode="lines+markers", name=name, line=dict(color=col)))
        fig.add_hline(y=100 * d[lim], line=dict(color=col, dash="dot", width=1))
    fig.add_trace(go.Scatter(x=[d["m"]], y=[100 * d["flip_now"]], mode="markers", name="Simulation mit den gewählten Einstellungen",
                             error_y=dict(type="constant", value=200 * d["flip_now_se"], visible=True), marker=dict(size=12, color="black", symbol="diamond")))
    return _layout(fig, "Zahl der Fragen m (logarithmisch)", "Läufe mit anderer Wahl (%)", xlog=True, xrange=_logrange(0.9, 1100), yrange=[-3, 103], height=380)
