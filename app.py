"""
Sonar Lab — interface Dash.

Étape 1 : placer le sous-marin (immersion, cap).
Étape 2 : placer la frégate porteuse du sonar de coque (cap), voir la
géométrie frégate → sous-marin (distance, relèvement, aspect, coupe verticale).

    python app.py                     # http://127.0.0.1:8050
    python app.py --port 8060 --debug
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html

from sonar_tp.environment import load_netcdf_environment, synthetic_environment
from sonar_tp.figures import (LAYERS, map_figure, profile_figure, section_figure,
                              ship_view_figure, side_view_figure)
from sonar_tp.physics import sound_speed_mackenzie
from sonar_tp.ship import FRIGATE, aspect_angle, offset, range_bearing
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
# Calculs
# ---------------------------------------------------------------------------
def max_depth_allowed(fond):
    return max(fond - SUB.diametre / 2 - SUB.marge_fond, 0.0)


def point_info(env, lat, lon, depth=0.0):
    fond = env.bathy_at(lat, lon)
    z, T, S = env.profile_at(lat, lon)
    c = sound_speed_mackenzie(T, S, z)
    # Profondeur de couche (sonic layer depth) : maximum de c dans les 400 premiers mètres
    m = z <= min(fond, 400.0)
    k = int(np.argmax(c[m])) if m.any() else 0
    sld = float(z[m][k]) if m.any() and k > 0 else 0.0
    # Thermocline : gradient de célérité le plus négatif dans les 300 premiers mètres
    mt = z <= min(fond, 300.0)
    g = np.gradient(c[mt], z[mt]) if mt.sum() > 2 else np.array([0.0])
    thermo = float(z[mt][int(np.argmin(g))]) if mt.sum() > 2 and g.min() < -0.05 else 0.0
    return dict(
        fond=fond, sous_quille=fond - depth - SUB.diametre / 2,
        T=float(np.interp(depth, z, T)), S=float(np.interp(depth, z, S)), c=float(np.interp(depth, z, c)),
        hs=env.hs_at(lat, lon), tp=env.tp_at(lat, lon), sld=sld, thermo=thermo, c_surf=float(c[0]),
    )


def sub_info(env, sub):
    return point_info(env, sub["lat"], sub["lon"], sub["depth"])


def geometry(ship, sub):
    dist, brg = range_bearing(ship["lat"], ship["lon"], sub["lat"], sub["lon"])
    _, brg_back = range_bearing(sub["lat"], sub["lon"], ship["lat"], ship["lon"])
    gisement = (brg - ship["heading"] + 180) % 360 - 180   # relatif à l'avant de la frégate
    return dict(dist=dist, bearing=brg, gisement=gisement,
                aspect=aspect_angle(sub["heading"], brg_back))


def aspect_label(a):
    if a < 30:
        return "de face"
    if a > 150:
        return "de l'arrière"
    if 60 <= a <= 120:
        return "par le travers"
    return "oblique"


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


def default_ship(env, sub, dist=12000.0):
    """Place la frégate à ~12 km du sous-marin, sur un point de mer navigable."""
    for d in (dist, 8000.0, 5000.0, 20000.0):
        for b in (90, 0, 180, 270, 45, 135, 225, 315):
            la, lo = offset(sub["lat"], sub["lon"], d, b)
            if env.is_sea(la, lo) and env.bathy_at(la, lo) > FRIGATE.fond_mini:
                return dict(lat=la, lon=lo, heading=float((b + 180) % 360))
    return dict(lat=sub["lat"], lon=sub["lon"], heading=0.0)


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
SHIP0 = default_ship(env0, SUB0)

app = Dash(__name__, title="Sonar Lab", update_title=None)
app.layout = html.Div(className="app", children=[
    dcc.Store(id="sub", data=SUB0),
    dcc.Store(id="ship", data=SHIP0),
    html.Header(className="header", children=[
        html.Div(className="brand", children=[
            html.Div("◉", className="logo"),
            html.Div([html.Div("SONAR LAB", className="brand-title"),
                      html.Div("Sonar de coque contre sous-marin · mise en place", className="brand-sub")]),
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
            card("Placer sur la carte", [
                dcc.RadioItems(id="mode", value="sub", className="radio-seg", options=[
                    {"label": "Sous-marin", "value": "sub"},
                    {"label": "Frégate", "value": "ship"},
                ]),
                html.Div("Choisissez l'objet, puis cliquez sur la carte.", className="hint"),
                html.Div(id="click-msg", className="msg"),
            ]),
            card("Frégate · sonar de coque", [
                html.Div(id="ship-pos", className="pos amber"),
                html.Label("Cap (°)", htmlFor="ship-heading", className="field-label"),
                dcc.Input(id="ship-heading", type="number", value=round(SHIP0["heading"]), min=0, max=359,
                          step=1, debounce=True, className="field amber"),
                html.Div(className="chips", children=[
                    html.Button("Cap sur le sous-marin", id="ship-aim", className="chip"),
                ]),
                html.Div(className="spec", children=[
                    html.Span(f"Longueur {FRIGATE.longueur:.0f} m"),
                    html.Span(f"Tirant d'eau {FRIGATE.tirant_eau:.1f} m"),
                    html.Span(f"Antenne à {FRIGATE.immersion_sonar:.0f} m"),
                    html.Span("Dôme sous l'étrave"),
                ]),
            ], className="ship-card"),
            card("Sous-marin", [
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
                html.Div(className="spec", children=[
                    html.Span(f"Longueur {SUB.longueur:.0f} m"), html.Span(f"Diamètre {SUB.diametre:.0f} m"),
                    html.Span(f"Kiosque {SUB.kiosque_haut:.1f} m"),
                    html.Span(f"Garde au fond {SUB.marge_fond:.0f} m"),
                ]),
            ]),
            card("Champ affiché", [
                dcc.RadioItems(id="layer", options=[{"label": v["label"], "value": k} for k, v in LAYERS.items()],
                               value="bathy", className="radio-pills"),
                html.Div("T, S et célérité sont affichées à l'immersion du sous-marin.", className="hint"),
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
                    dcc.Tabs(id="scale-tab", value="sub", className="tabs", children=[
                        dcc.Tab(label="Sous-marin", value="sub", className="tab", selected_className="tab--sel"),
                        dcc.Tab(label="Frégate", value="ship", className="tab", selected_className="tab--sel"),
                    ]),
                    dcc.Graph(id="side", config={"displaylogo": False}),
                ]),
            ]),
            html.Div(className="panel", children=[dcc.Graph(id="section", config={"displaylogo": False})]),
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
    State("sub", "data"), State("mode", "value"),
    prevent_initial_call=True,
)
def update_sub(click, depth, heading, source, n1, n2, n3, n4, sub, mode):
    sub = dict(sub)
    env = get_env(source)
    trig = ctx.triggered_id
    msg = ""

    if trig == "source" and not env.is_sea(sub["lat"], sub["lon"]):
        sub["lat"], sub["lon"] = env.default_point()
        msg = "Position hors de la zone : sous-marin replacé."
    if trig == "map" and click and mode == "sub":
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
    info = point_info(env, sub["lat"], sub["lon"])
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
    Output("ship", "data"), Output("ship-heading", "value"), Output("click-msg", "children"),
    Input("map", "clickData"), Input("ship-heading", "value"), Input("source", "value"),
    Input("ship-aim", "n_clicks"),
    State("ship", "data"), State("sub", "data"), State("mode", "value"),
    prevent_initial_call=True,
)
def update_ship(click, heading, source, n_aim, ship, sub, mode):
    ship = dict(ship)
    env = get_env(source)
    trig = ctx.triggered_id
    msg = ""
    if trig == "source" and not env.is_sea(ship["lat"], ship["lon"]):
        ship = default_ship(env, sub)
    if trig == "map" and click and mode == "ship":
        p = click["points"][0]
        lat, lon = float(p["y"]), float(p["x"])
        if not env.is_sea(lat, lon):
            msg = "Ce point est à terre."
        else:
            if env.bathy_at(lat, lon) < FRIGATE.fond_mini:
                msg = f"Trop peu d'eau pour la frégate (< {FRIGATE.fond_mini:.0f} m)."
            else:
                ship["lat"], ship["lon"] = lat, lon
    if trig == "ship-heading" and heading is not None:
        ship["heading"] = float(heading) % 360
    if trig == "ship-aim":
        _, brg = range_bearing(ship["lat"], ship["lon"], sub["lat"], sub["lon"])
        ship["heading"] = round(brg)
    return ship, round(ship["heading"]), msg


@app.callback(
    Output("map", "figure"), Output("side", "figure"), Output("section", "figure"),
    Output("profiles", "figure"), Output("kpis", "children"), Output("pos", "children"),
    Output("ship-pos", "children"), Output("badge", "children"),
    Input("sub", "data"), Input("ship", "data"), Input("layer", "value"), Input("source", "value"),
    Input("scale-tab", "value"),
)
def render(sub, ship, layer, source, tab):
    env = get_env(source)
    info = sub_info(env, sub)
    info_ship = point_info(env, ship["lat"], ship["lon"], FRIGATE.immersion_sonar)
    geo = geometry(ship, sub)
    sit, tone = situation(sub, info)

    kpis = [
        kpi("Distance", f"{geo['dist'] / 1000:.2f}", "km"),
        kpi("Relèvement", f"{geo['bearing']:.0f}", "°"),
        kpi("Gisement", f"{geo['gisement']:+.0f}", "°"),
        kpi("Aspect", f"{geo['aspect']:.0f}", f"° · {aspect_label(geo['aspect'])}"),
        kpi("Immersion SM", f"{sub['depth']:.0f}", "m"),
        kpi("Fond SM / frég.", f"{info['fond']:.0f} / {info_ship['fond']:.0f}", "m"),
        kpi("Houle Hs", f"{info_ship['hs']:.1f}", "m"),
        kpi("Situation SM", sit, "", tone),
    ]

    def fmt(lat, lon):
        return [html.Span(f"{abs(lat):.3f}° {'N' if lat >= 0 else 'S'}"),
                html.Span(f"{abs(lon):.3f}° {'E' if lon >= 0 else 'W'}")]

    side = (ship_view_figure(env, ship, info_ship) if tab == "ship" else side_view_figure(env, sub, info))
    badge = [html.Span("●", className="dot"), env.name]
    return (map_figure(env, layer, sub, ship, geo), side, section_figure(env, ship, sub, geo, info_ship),
            profile_figure(env, sub, info, ship), kpis, fmt(sub["lat"], sub["lon"]),
            fmt(ship["lat"], ship["lon"]), badge)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    app.run(debug=a.debug, port=a.port)
