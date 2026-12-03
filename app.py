"""
Sonar Lab — interface Dash.

Étape 1 : positionner un sous-marin sur la carte (clic), régler son immersion
et son cap, visualiser la vue de côté à l'échelle et les profils T/S/c.

    python app.py                     # http://127.0.0.1:8050
    python app.py --port 8060 --debug
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from sonar_tp.environment import load_netcdf_environment, synthetic_environment
from sonar_tp.figures import LAYERS, map_figure, profile_figure, side_view_figure
from sonar_tp.physics import sound_speed_mackenzie
from sonar_tp.submarine import SUB

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Sources d'environnement
# ---------------------------------------------------------------------------
def discover_sources():
    src = {}
    for f in sorted((ROOT / "data").glob("*.nc"), reverse=True):
        src[f"nc:{f.name}"] = f"Copernicus · {f.stem}"
    src["synth:ete"] = "Synthétique · été"
    src["synth:hiver"] = "Synthétique · hiver"
    return src


SOURCES = discover_sources()


@lru_cache(maxsize=6)
def get_env(key):
    kind, name = key.split(":", 1)
    if kind == "nc":
        return load_netcdf_environment(ROOT / "data" / name)
    return synthetic_environment(name)


# ---------------------------------------------------------------------------
# Calculs liés au sous-marin
# ---------------------------------------------------------------------------
def max_depth_allowed(fond):
    return max(fond - SUB.diametre / 2 - SUB.marge_fond, 0.0)


def sub_info(env, sub):
    fond = env.bathy_at(sub["lat"], sub["lon"])
    z, T, S = env.profile_at(sub["lat"], sub["lon"])
    c = sound_speed_mackenzie(T, S, z)
    d = sub["depth"]
    # Profondeur de couche (sonic layer depth) : maximum de c dans les 400 premiers mètres
    m = z <= min(fond, 400.0)
    k = int(np.argmax(c[m])) if m.any() else 0
    sld = float(z[m][k]) if m.any() and k > 0 else 0.0
    # Thermocline : gradient de célérité le plus négatif dans les 300 premiers mètres
    mt = z <= min(fond, 300.0)
    g = np.gradient(c[mt], z[mt]) if mt.sum() > 2 else np.array([0.0])
    thermo = float(z[mt][int(np.argmin(g))]) if mt.sum() > 2 and g.min() < -0.05 else 0.0
    return dict(
        fond=fond, sous_quille=fond - d - SUB.diametre / 2,
        T=float(np.interp(d, z, T)), S=float(np.interp(d, z, S)), c=float(np.interp(d, z, c)),
        hs=env.hs_at(sub["lat"], sub["lon"]), tp=env.tp_at(sub["lat"], sub["lon"]),
        sld=sld, thermo=thermo, c_surf=float(c[0]),
    )


def situation(sub, info):
    d = sub["depth"]
    if d <= 0:
        return "En surface", "neutral"
    if d <= SUB.immersion_periscopique:
        return "Immersion périscopique", "neutral"
    if info["sld"] > 0 and d > info["sld"]:
        return f"Sous la couche ({info['sld']:.0f} m)", "good"
    if info["sld"] > 0:
        return f"Dans la couche ({info['sld']:.0f} m)", "warn"
    if info["thermo"] > 0 and d > info["thermo"]:
        return f"Sous la thermocline ({info['thermo']:.0f} m)", "good"
    return "Pas de couche (gradient négatif)", "warn"


# ---------------------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------------------
def card(title, children, className=""):
    return html.Div(className=f"card {className}", children=[html.Div(title, className="card-title"), *children])


def kpi(label, value, unit="", tone=""):
    return html.Div(className=f"kpi {tone}", children=[
        html.Div(label, className="kpi-label"),
        html.Div([html.Span(value, className="kpi-value"), html.Span(unit, className="kpi-unit")]),
    ])


first_key = next(iter(SOURCES))
env0 = get_env(first_key)
lat0, lon0 = env0.default_point()
SUB0 = dict(lat=lat0, lon=lon0, depth=100.0, heading=270.0)

app = Dash(__name__, title="Sonar Lab", update_title=None)
app.layout = html.Div(className="app", children=[
    dcc.Store(id="sub", data=SUB0),
    html.Header(className="header", children=[
        html.Div(className="brand", children=[
            html.Div("◉", className="logo"),
            html.Div([html.Div("SONAR LAB", className="brand-title"),
                      html.Div("Étape 1 · Positionner le sous-marin", className="brand-sub")]),
        ]),
        html.Div(id="badge", className="badge"),
    ]),
    html.Div(className="layout", children=[
        # ---------------- Panneau de contrôle ----------------
        html.Aside(className="sidebar", children=[
            card("Environnement", [
                dcc.RadioItems(id="source", options=[{"label": v, "value": k} for k, v in SOURCES.items()],
                               value=first_key, className="radio-list"),
            ]),
            card("Sous-marin", [
                html.Div(className="hint", children="Cliquez sur la carte pour le positionner."),
                html.Div(id="pos", className="pos"),
                html.Label("Immersion de l'axe (m)", htmlFor="depth", className="field-label"),
                dcc.Input(id="depth", type="number", value=SUB0["depth"], min=0, step=1,
                          debounce=True, className="field"),
                html.Div(className="chips", children=[
                    html.Button("Surface", id="p-surf", className="chip"),
                    html.Button("Périscope", id="p-peri", className="chip"),
                    html.Button("Sous la couche / thermocline", id="p-layer", className="chip"),
                    html.Button("Près du fond", id="p-bottom", className="chip"),
                ]),
                html.Label("Cap (°)", htmlFor="heading", className="field-label"),
                dcc.Input(id="heading", type="number", value=SUB0["heading"], min=0, max=359, step=1,
                          debounce=True, className="field"),
                html.Div(id="msg", className="msg"),
            ]),
            card("Champ affiché", [
                dcc.RadioItems(id="layer", options=[{"label": v["label"], "value": k} for k, v in LAYERS.items()],
                               value="bathy", className="radio-pills"),
                html.Div("T, S et célérité sont affichées à l'immersion du sous-marin.", className="hint"),
            ]),
            card("Sous-marin standard", [
                html.Div(className="spec", children=[
                    html.Span(f"Longueur {SUB.longueur:.0f} m"), html.Span(f"Diamètre {SUB.diametre:.0f} m"),
                    html.Span(f"Kiosque {SUB.kiosque_haut:.1f} m"), html.Span(f"Garde au fond {SUB.marge_fond:.0f} m"),
                ]),
            ]),
        ]),
        # ---------------- Zone principale ----------------
        html.Main(className="main", children=[
            html.Div(id="kpis", className="kpis"),
            html.Div(className="row", children=[
                html.Div(className="panel grow", children=[
                    dcc.Graph(id="map", config={"displaylogo": False, "scrollZoom": True,
                                                "modeBarButtonsToRemove": ["select2d", "lasso2d"]}),
                ]),
                html.Div(className="panel side", children=[
                    dcc.Graph(id="side", config={"displaylogo": False}),
                ]),
            ]),
            html.Div(className="panel", children=[dcc.Graph(id="profiles", config={"displaylogo": False})]),
        ]),
    ]),
])


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@app.callback(
    Output("sub", "data"), Output("depth", "value"), Output("heading", "value"), Output("msg", "children"),
    Input("map", "clickData"), Input("depth", "value"), Input("heading", "value"), Input("source", "value"),
    Input("p-surf", "n_clicks"), Input("p-peri", "n_clicks"), Input("p-layer", "n_clicks"),
    Input("p-bottom", "n_clicks"),
    State("sub", "data"),
    prevent_initial_call=True,
)
def update_sub(click, depth, heading, source, *_args):
    sub = dict(_args[-1])
    env = get_env(source)
    trig = ctx.triggered_id
    msg = ""

    if trig == "source" and not env.is_sea(sub["lat"], sub["lon"]):
        sub["lat"], sub["lon"] = env.default_point()
        msg = "Position hors de la zone : sous-marin replacé."
    if trig == "map" and click:
        p = click["points"][0]
        lat, lon = float(p["y"]), float(p["x"])
        if env.is_sea(lat, lon):
            sub["lat"], sub["lon"] = lat, lon
        else:
            msg = "Ce point est à terre."
    if trig == "heading" and heading is not None:
        sub["heading"] = float(heading) % 360
    if trig == "depth" and depth is not None:
        sub["depth"] = max(float(depth), 0.0)

    fond = env.bathy_at(sub["lat"], sub["lon"])
    info = sub_info(env, {**sub, "depth": 0.0})
    presets = {"p-surf": 0.0, "p-peri": SUB.immersion_periscopique,
               "p-layer": (info["sld"] + 40.0) if info["sld"] > 0
               else (info["thermo"] + 30.0 if info["thermo"] > 0 else 80.0),
               "p-bottom": max_depth_allowed(fond)}
    if trig in presets:
        sub["depth"] = presets[trig]

    zmax = max_depth_allowed(fond)
    if sub["depth"] > zmax:
        sub["depth"] = round(zmax, 1)
        msg = (f"Fond à {fond:.0f} m : immersion limitée à {zmax:.0f} m "
               f"(garde de {SUB.marge_fond:.0f} m sous la quille).")
    return sub, round(sub["depth"], 1), round(sub["heading"]), msg


@app.callback(
    Output("map", "figure"), Output("side", "figure"), Output("profiles", "figure"),
    Output("kpis", "children"), Output("pos", "children"), Output("badge", "children"),
    Input("sub", "data"), Input("layer", "value"), Input("source", "value"),
)
def render(sub, layer, source):
    env = get_env(source)
    info = sub_info(env, sub)
    sit, tone = situation(sub, info)
    kpis = [
        kpi("Immersion", f"{sub['depth']:.0f}", "m"),
        kpi("Fond", f"{info['fond']:.0f}", "m"),
        kpi("Sous quille", f"{info['sous_quille']:.0f}", "m", "warn" if info["sous_quille"] < 30 else ""),
        kpi("Température", f"{info['T']:.2f}", "°C"),
        kpi("Salinité", f"{info['S']:.2f}", "psu"),
        kpi("Célérité", f"{info['c']:.1f}", "m/s"),
        kpi("Houle Hs", f"{info['hs']:.1f}", "m"),
        kpi("Situation", sit, "", tone),
    ]
    ns = "N" if sub["lat"] >= 0 else "S"
    ew = "E" if sub["lon"] >= 0 else "W"
    pos = [html.Span(f"{abs(sub['lat']):.3f}° {ns}"), html.Span(f"{abs(sub['lon']):.3f}° {ew}")]
    badge = [html.Span("●", className="dot"), env.name]
    return (map_figure(env, layer, sub), side_view_figure(env, sub, info),
            profile_figure(env, sub, info), kpis, pos, badge)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    app.run(debug=a.debug, port=a.port)
