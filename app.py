"""
Ping & Seek (dépôt sonar-lab) — interface Dash.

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
import uuid
from collections import OrderedDict

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from sonar_tp.environment import load_netcdf_environment, synthetic_environment
from sonar_tp.display import ppi_data, ppi_image
from sonar_tp.method_text import SECTIONS, TIPS
from sonar_tp.equations import LAYER_EQ, TAB_EQ, eq_box
from sonar_tp.mines import SEABEDS, litto3d_files, survey as mines_survey, apply_classifier as mines_apply_ia
from sonar_tp.figures import waterfall_figure
from ml.waterfall import waterfall
from sonar_tp.figures import ia_inputs_figure, mines_scene_figure, mines_snippets_figure, mines_view_figure
from sonar_tp.figures import MINE_COLORS
from sonar_tp.figures import (LAYERS, compare_figure, grid_zoom_figure, ia2_patches_figure, ia2_sas_figure,
                              ia2_screen_figure, mines_geometry_figure, mines_image_figure, sas_depth_figure,
                              sas_map_figure, sas_raw_figure,
                              map_figure, zoom_click_latlon, zoom_figure,
                              ping_budget_figure, tl_depth_figure,
                              ping_section_figure, ppi_figure,
                              ping_signal_figure, profile_figure, section_figure,
                              ship_view_figure, side_view_figure)
from ml.infer2 import analyse as analyse2, checkpoint_inputs, sas_for_ping
from ml.objects import CLASSES as IA_CLASSES, SUB as IA_SUB
from sonar_tp.audio import make_audio, make_survey_audio
from sonar_tp.simulation import PingParams, reaching_paths, run_ping, sonar_position
from sonar_tp.physics import absorption_francois_garrison, sound_speed_mackenzie, wenz_noise_db, wind_from_hs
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
    if not src:  # secours : aucun fichier téléchargé
        src["synth:ete"] = "Synthétique (aucun fichier Copernicus dans data/)"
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


PINGS: "OrderedDict[str, dict]" = OrderedDict()   # résultats gardés côté serveur


REF_KEYS: set = set()


def store_ping(res):
    key = uuid.uuid4().hex
    PINGS[key] = res
    while len(PINGS) > 8:
        old = next((k for k in PINGS if k not in REF_KEYS), None)
        if old is None:
            break
        PINGS.pop(old)
    return key


def same_geometry(res, ship, sub):
    a, b = res["stamp"]["ship"], res["stamp"]["sub"]
    return all(abs(a[k] - ship[k]) < 1e-9 for k in ("lat", "lon")) and \
        all(abs(b[k] - sub[k]) < 1e-9 for k in ("lat", "lon", "depth", "heading")) and \
        abs(b.get("speed", 0.0) - sub.get("speed", 0.0)) < 1e-9


# ---------------------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------------------
def card(title, children, className=""):
    return html.Div(className=f"card {className}", children=[html.Div(title, className="card-title"), *children])


def echo_times_text(arrivals, Tp, max_groups=4):
    """Instants des échos dans le son. Plusieurs trajets (direct, rebond en surface…) arrivent souvent presque
    en même temps : on les regroupe quand ils sont plus proches que l'impulsion (indiscernables à l'oreille)."""
    arr = sorted(arrivals, key=lambda a: a["t"])
    tol = max(0.02, 0.5 * Tp)
    groups = []
    for a in arr:
        if groups and a["t"] - groups[-1][0]["t"] < tol:
            groups[-1].append(a)
        else:
            groups.append([a])
    parts = []
    for g in groups[:max_groups]:
        t = g[0]["t"] + 0.6
        parts.append(f"{t:.2f} s" + (f" ({len(g)} trajets quasi simultanés : "
                                      + ", ".join(sorted({x['retour'] for x in g})) + ")" if len(g) > 1 else ""))
    more = f", et {len(groups) - max_groups} autre(s)" if len(groups) > max_groups else ""
    return ("écho à " if len(groups) == 1 else "échos à ") + ", ".join(parts) + more


def ia_inputs_box(c, z_true=None):
    """Cadre cyan : exactement ce que reçoit le réseau utilisé par l'appli pour ce candidat (selon ses entrées) :
    vignette PPI, vignette SAS idéalisée (sas_fast, pas la rétroprojection affichée au-dessus), profondeur."""
    inp = checkpoint_inputs() or ("ppi", "sas")
    zb = c["z_bottom"]
    depth_txt = f"profondeur estimée {c['z_est']:.0f} m · fond {zb:.0f} m" + (
        f" (vérité : {z_true:.0f} m)" if z_true is not None else "")
    return html.Div(className="ia-inputs", children=[
        html.Div(f"🧠 Données utilisées par l'IA pour ce ping ({len(inp)} entrée(s) du réseau)",
                 className="ia-inputs-title"),
        html.Div(className="hint", children=[
            "Le réseau ne voit ni les données brutes ni l'image focalisée ci-dessus. Il reçoit la vignette PPI de "
            "l'écho" + (" et une vignette SAS " if "sas" in inp else ""),
            *([html.B("idéalisée"), " (calcul rapide qui dessine directement le résultat d'un SAS parfait : "
               "trajectoire exacte, cible immobile, résolutions c/2B × D/2 ; c'est ce qui permet d'en générer des "
               "milliers pour l'entraînement)"] if "sas" in inp else []),
            "."]),
        dcc.Graph(figure=ia_inputs_figure(c), config={"displaylogo": False}),
        html.Div(className="ia-depth", children=(
            [html.B("Entrée 3 · profondeur : "), depth_txt] if "depth" in inp else
            [html.B("Profondeur : non utilisée par l'IA. "),
             f"L'étude d'ablation montre qu'elle n'apporte rien quand l'image SAS est déjà là "
             f"(détection 98,3 % sans, 97,9 % avec, à 1 % de fausses alarmes) : on garde le modèle le plus simple. "
             f"Pour information : {depth_txt}."])),
    ])


def tip(key):
    """Petite pastille « i » : l'équation ou l'explication apparaît au survol."""
    return html.Span("i", className="tip", **{"data-tip": TIPS[key]})


def kpi(label, value, unit="", tone="", tip_key=None):
    return html.Div(className=f"kpi {tone}", children=[
        html.Div([label, tip(tip_key)] if tip_key else label, className="kpi-label"),
        html.Div([html.Span(value, className="kpi-value"), html.Span(unit, className="kpi-unit")]),
    ])


def default_scenario(env, max_pings=10):
    """Scénario de départ « qui marche » : sous-marin détectable par le sonar de coque.

    Sous-marin en eau profonde, à faible immersion (dans la couche de surface s'il y en a une),
    vu par le travers (écho maximal) ; frégate à quelques km, cap sur lui. Chaque candidat est
    vérifié par un ping allégé avec bruit (détection à la bonne distance et excès de signal > 0).
    En été, la thermocline crée une zone d'ombre proche : la recherche rapproche alors la frégate.
    """
    lat, lon = env.default_point()
    info = point_info(env, lat, lon)
    zmax = max_depth_allowed(info["fond"])
    if info["sld"] > 0:
        depths = [float(np.clip(0.6 * info["sld"], 25.0, max(min(60.0, info["sld"] - 10.0), 25.0)))]
    else:
        depths = [30.0]
    depths.append(20.0)
    depths = [min(d, zmax) for d in dict.fromkeys(depths)]

    bearings = []
    for brg in (90, 270, 0, 180, 45, 135, 225, 315):
        la, lo = offset(lat, lon, 3000.0, brg)
        if env.is_sea(la, lo) and env.bathy_at(la, lo) > FRIGATE.fond_mini:
            bearings.append(brg)
        if len(bearings) == 1:
            break
    bearings = bearings or [90]

    fallback, n = None, 0
    # sans couche de surface (été), la zone d'ombre commence près : on commence plus près
    dists = (4000.0, 3000.0, 2000.0, 1500.0, 1000.0) if info["sld"] > 0 else (2000.0, 1500.0, 1000.0, 3000.0)
    for dist in dists:
        for depth in depths:
            for brg in bearings:
                la, lo = offset(lat, lon, dist, brg)
                sub = dict(lat=lat, lon=lon, depth=depth, heading=float((brg + 90) % 360))
                ship = dict(lat=la, lon=lo, heading=float((brg + 180) % 360))
                fallback = fallback or (sub, ship)
                if n >= max_pings:
                    return fallback
                n += 1
                try:
                    res = run_ping(env, ship, sub, PingParams(bruit=True),
                                   geometry(ship, sub)["aspect"])
                except Exception:  # un environnement exotique ne doit pas bloquer le démarrage
                    continue
                near = [d for d in res["detections"] if abs(d["r_km"] - dist / 1000) < 0.25]
                if near and res["budget"].get("SE", -1) > 0:
                    return sub, ship
    return fallback


first_key = next(iter(SOURCES))
env0 = get_env(first_key)
SUB0, SHIP0 = default_scenario(env0)
# Scénario de démonstration : la frégate reste où le scénario de base l'a mise (eau profonde) ; le sous-marin est
# placé à 11 km d'elle, à 100 m d'immersion, dans la direction où le fond est le plus profond.
def _demo_sub(env, ship, sub, dist=11000.0, depth=100.0):
    _, b0 = range_bearing(ship["lat"], ship["lon"], sub["lat"], sub["lon"])
    best = None
    for k in range(0, 360, 15):
        b = (b0 + k) % 360
        la, lo = offset(ship["lat"], ship["lon"], dist, b)
        if not env.is_sea(la, lo):
            continue
        fond = env.bathy_at(la, lo)
        if max_depth_allowed(fond) >= depth and (best is None or fond > best[0]):
            best = (fond, la, lo, b)
    if best is None:
        return sub, ship
    _, la, lo, b = best
    return (dict(sub, lat=la, lon=lo, depth=depth, heading=float((b + 90) % 360)),
            dict(ship, heading=float(b)))


SUB0, SHIP0 = _demo_sub(env0, SHIP0, SUB0)
SUB0["speed"] = 20.0
SPEEDS = (20,)               # nœuds (vitesse unique : trace bien visible sur le waterfall)

app = Dash(__name__, title="Ping & Seek · cache-cache sous la thermocline", update_title=None,
           suppress_callback_exceptions=True)   # contrôles créés à la volée (onglet Waterfall)

# ---------------------------------------------------------------------------
# Mode « Chasse aux mines » : drone + sonar latéral / SAS, fond, mines, rochers
# ---------------------------------------------------------------------------
def _num(id_, label, value, mn, mx, step, tip_key=None):
    return html.Div([html.Label([label, tip(tip_key)] if tip_key else label, className="field-label"),
                     dcc.Input(id=id_, type="number", value=value, min=mn, max=mx, step=step, className="num",
                               debounce=True)])


MCM_LAYOUT = html.Div(id="mcm-layout", className="layout", style={"display": "none"}, children=[
    html.Aside(className="sidebar", children=[
        card("Le levé", [
            html.Div("Un drone sous-marin suit une ligne droite à quelques mètres du fond et image sur son côté "
                     "(tribord) une bande de 100 m.", className="hint"),
            html.Label(["Fond", tip("mcm_seabed")], className="field-label"),
            dcc.RadioItems(id="mcm-seabed", value="rides", className="radio-list", options=[
                {"label": v, "value": k} for k, v in SEABEDS.items()]),
            html.Div(id="mcm-litto-hint", className="hint"),
            html.Div(className="grid2", children=[
                _num("mcm-mines", "Mines", 3, 0, 8, 1, "mcm_mines"), _num("mcm-rocks", "Rochers (leurres)", 4, 0, 12, 1, "mcm_rocks")]),
            html.Div(className="grid2", children=[
                _num("mcm-alt", "Altitude du drone (m)", 15, 3, 40, 1, "mcm_alt"),
                _num("mcm-freq", "Fréquence (kHz)", 100, 50, 400, 10, "mcm_freq")]),
            html.Div(className="grid2", children=[
                html.Div(children=[html.Label(["Pings moyennés", tip("mcm_looks")], className="field-label"),
                                   dcc.RadioItems(id="mcm-looks", value=1, className="radio-seg amber-seg seg3",
                                                  options=[{"label": str(v), "value": v} for v in (1, 4, 16)])]),
                html.Div(children=[html.Label(["Vues (passes)", tip("mcm_views")], className="field-label"),
                                   dcc.RadioItems(id="mcm-views", value=1, className="radio-seg amber-seg seg3",
                                                  options=[{"label": str(v), "value": v} for v in (1, 2, 4)])])]),
            html.Label("Antenne", className="field-label"),
            dcc.RadioItems(id="mcm-sas", value="sas", className="radio-seg amber-seg", options=[
                {"label": html.Span(["SAS", tip("mcm_sas")]), "value": "sas"},
                {"label": html.Span(["Latéral classique", tip("mcm_lat")]), "value": "lat"}]),
            dcc.Checklist(id="mcm-truth", value=["on"], className="checks", options=[
                {"label": html.Span(["Afficher la vérité (croix)", tip("mcm_truth")]), "value": "on"}]),
            dcc.Checklist(id="mcm-sound", value=["on"], className="checks", options=[
                {"label": html.Span(["🔊 Son du levé (pings de la passe 1)", tip("mcm_sound")]), "value": "on"}]),
            html.Button("▶  LANCER LE LEVÉ", id="mcm-btn", className="ping-btn"),
            html.Div(id="mcm-msg", className="hint"),
            html.Div(className="hint", style={"marginTop": "10px"}, children=[
                "Le levé détecte les ombres et les classe par règles ", tip("mcm_rules"),
                ". Puis l'IA affine la classification ", tip("mcm_cnn"), " :"]),
            html.Button("🧠  Classification IA", id="mcm-ia-btn", className="ia-btn"),
            html.Div(id="mcm-audio", className="audio"),
            html.Div(id="mcm-audio-status", className="msg"),
        ]),
    ]),
    html.Main(className="main", children=[
        html.Div(className="panel", children=[
            html.Div(id="mcm-body", children=html.Div(
                "Réglez le levé à gauche puis cliquez sur « Lancer le levé ».", className="paths hint")),
        ]),
    ]),
])


app.layout = html.Div(className="app", children=[
    dcc.Store(id="sub", data=SUB0),
    dcc.Store(id="ship", data=SHIP0),
    html.Header(className="header", children=[
        html.Div(className="brand", children=[
            html.Div("◉", className="logo"),
            html.Div([html.Div("PING & SEEK", className="brand-title"),
                      html.Div("Cache-cache acoustique sous la thermocline · propagation, détection, IA",
                               className="brand-sub")]),
        ]),
        dcc.RadioItems(id="app-mode", value="asw", className="radio-seg mode-switch", options=[
            {"label": "Lutte anti-sous-marine", "value": "asw"},
            {"label": "Chasse aux mines", "value": "mcm"}]),
        html.Div(id="badge", className="badge"),
    ]),
    MCM_LAYOUT,
    html.Div(id="asw-layout", className="layout", children=[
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
                # Réglages du sous-marin (affichés quand « Sous-marin » est choisi)
                html.Div(id="sub-panel", className="obj-panel sub", children=[
                    html.Div(id="pos", className="pos"),
                    html.Div(className="grid2", children=[
                        html.Div([html.Label("Immersion (m)", htmlFor="depth", className="field-label"),
                                  dcc.Input(id="depth", type="number", value=SUB0["depth"], min=0, step=1,
                                            debounce=True, className="field")]),
                        html.Div([html.Label("Cap (°)", htmlFor="heading", className="field-label"),
                                  dcc.Input(id="heading", type="number", value=SUB0["heading"], min=0, max=359,
                                            step=1, debounce=True, className="field")]),
                    ]),
                    html.Label(["Vitesse", tip("speed")], className="field-label"),
                    dcc.RadioItems(id="sub-speed", value=SUB0["speed"], className="radio-seg", options=[
                        {"label": f"{v} nds", "value": float(v)} for v in SPEEDS]),
                    html.Div(className="chips", children=[
                        html.Button("Surface", id="p-surf", className="chip"),
                        html.Button("Périscope", id="p-peri", className="chip"),
                        html.Button("Sous la couche", id="p-layer", className="chip"),
                        html.Button("Près du fond", id="p-bottom", className="chip"),
                    ]),
                    html.Div(id="msg", className="msg"),
                    html.Div(className="spec", children=[
                        html.Span(f"Longueur {SUB.longueur:.0f} m"), html.Span(f"Diamètre {SUB.diametre:.0f} m"),
                        html.Span(f"Kiosque {SUB.kiosque_haut:.1f} m"),
                        html.Span(f"Garde au fond {SUB.marge_fond:.0f} m"),
                    ]),
                ]),
                # Réglages de la frégate (affichés quand « Frégate » est choisie)
                html.Div(id="ship-panel", className="obj-panel ship", style={"display": "none"}, children=[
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
                ]),
            ]),
            card("Sonar · émission", [
                html.Div(id="sonar-hint", className="hint", children=[
                    "Réglages du sonar : choisissez « Frégate » dans « Placer sur la carte ». "
                    "Le ping utilise les réglages en cours."]),
                html.Div(id="sonar-settings", style={"display": "none"}, children=[
                    html.Label(["Type de sonar", tip("sonar")], className="field-label"),
                    dcc.RadioItems(id="sonar-type", value="coque", className="radio-seg amber-seg", options=[
                        {"label": "De coque", "value": "coque"}, {"label": "Remorqué (VDS)", "value": "remorque"}]),
                    html.Div(id="vds-params", className="grid2", style={"display": "none"}, children=[
                        html.Div([html.Label(["Immersion (m)", tip("vds_depth")], className="field-label"),
                                  dcc.Input(id="vds-depth", type="number", value=100, min=5, max=500, step=5,
                                            debounce=True, className="field amber")]),
                        html.Div([html.Label(["Remorque (m)", tip("tow")], className="field-label"),
                                  dcc.Input(id="vds-tow", type="number", value=300, min=50, max=1500, step=50,
                                            debounce=True, className="field amber")]),
                    ]),
                    html.Div(className="grid2", children=[
                        html.Div([html.Label(["Fréquence (kHz)", tip("f0")], className="field-label"),
                                  dcc.Input(id="f0", type="number", value=7.0, min=0.5, max=50, step=0.5,
                                            debounce=True, className="field amber")]),
                        html.Div([html.Label(["Niveau SL (dB)", tip("sl")], className="field-label"),
                                  dcc.Input(id="sl", type="number", value=225, min=180, max=240, step=1,
                                            debounce=True, className="field amber")]),
                    ]),
                    html.Label(["Impulsion", tip("pulse")], className="field-label"),
                    dcc.RadioItems(id="pulse", value="LFM", className="radio-seg amber-seg", options=[
                        {"label": "CW (fréquence pure)", "value": "CW"}, {"label": "LFM (chirp)", "value": "LFM"}]),
                    html.Div(className="grid2", children=[
                        html.Div([html.Label(["Durée (ms)", tip("tp")], className="field-label"),
                                  dcc.Input(id="tp", type="number", value=200, min=5, max=2000, step=5,
                                            debounce=True, className="field amber")]),
                        html.Div([html.Label(["Bande LFM (Hz)", tip("bw")], className="field-label"),
                                  dcc.Input(id="bw", type="number", value=1000, min=50, max=5000, step=50,
                                            debounce=True, className="field amber")]),
                        html.Div([html.Label(["Site (°, + bas)", tip("tilt")], className="field-label"),
                                  dcc.Input(id="tilt", type="number", value=0, min=-30, max=60, step=1,
                                            debounce=True, className="field amber")]),
                        html.Div([html.Label(["Ouverture vert. (°)", tip("bwv")], className="field-label"),
                                  dcc.Input(id="bwv", type="number", value=15, min=3, max=90, step=1,
                                            debounce=True, className="field amber")]),
                    ]),
                    html.Div(id="bw-note", className="hint", style={"marginTop": "6px"}),
                    html.Label("Effets pris en compte", className="field-label"),
                    dcc.Checklist(id="effects", value=["houle", "bruit"], className="checks", options=[
                        {"label": html.Span(["Houle (surface rugueuse, Hs local)", tip("houle")]), "value": "houle"},
                        {"label": html.Span(["Bruit ambiant (vent, trafic)", tip("bruit")]), "value": "bruit"},
                    ]),
                    html.Div("Aucun effet coché = cas idéal.", className="hint"),
                ]),
                dcc.Checklist(id="sound", value=["on"], className="checks", options=[
                    {"label": html.Span(["🔊 Son du ping (émission + échos)", tip("sound")]), "value": "on"}]),
                html.Button("🎯  Réglages conseillés (poursuite)", id="advice-btn", className="chip",
                            style={"width": "100%", "marginTop": "10px"}),
                dcc.Loading(html.Div(id="advice-msg", className="hint"), type="dot", color="#fbbf24"),
                html.Button("▶  PING", id="ping-btn", className="ping-btn"),
                html.Div(id="ping-msg", className="hint"),
                html.Div(id="ping-audio", className="audio"),
                html.Div(id="audio-status", className="msg"),
                html.Div(className="chips", children=[
                    html.Button("📌 Figer comme référence", id="ref-btn", className="chip"),
                    html.Button("Effacer", id="ref-clear", className="chip"),
                ]),
                html.Div(id="ref-msg", className="hint"),
                html.Div(className="ia-box", children=[
                    html.Div(["Détection par IA", tip("ia")], className="ia-title"),
                    dcc.Checklist(id="ia-decoys", value=["on"], className="checks", options=[
                        {"label": "Ajouter des leurres (épaves, bancs de poissons)", "value": "on"}]),
                    html.Label(["Fausses alarmes tolérées (Neyman-Pearson)", tip("neyman")], className="field-label"),
                    dcc.RadioItems(id="ia-pfa", value=0.05, className="radio-seg amber-seg", options=[
                        {"label": "Pfa 5 %", "value": 0.05}, {"label": "Pfa 1 %", "value": 0.01}]),
                    html.Button("🧠  Détection IA", id="ia-btn", className="ia-btn"),
                    html.Div(id="ia-msg", className="hint"),
                ]),
            ], className="ship-card"),
        ]),
        # ---------------- Zone principale ----------------
        html.Main(className="main", children=[
            html.Div(className="row", children=[
                html.Div(className="panel grow", children=[
                    html.Div(className="panel-head", children=[
                        html.Div(className="map-layer", children=[
                            html.Span("Champ affiché", className="field-label inline"),
                            dcc.RadioItems(id="layer", value="bathy", className="radio-pills small", options=[
                                {"label": v["label"], "value": k} for k, v in LAYERS.items()]),
                        ]),
                        html.Div("T, S et célérité : à l'immersion du sous-marin", className="hint"),
                    ]),
                    dcc.Graph(id="map", config={"displaylogo": False, "scrollZoom": True,
                                                "modeBarButtonsToRemove": ["select2d", "lasso2d"]}),
                    html.Div(id="map-eq"),
                ]),
                html.Div(className="panel side", children=[
                    dcc.Tabs(id="scale-tab", value="zoom", className="tabs", children=[
                        dcc.Tab(label="Vue zoomée", value="zoom", className="tab", selected_className="tab--sel"),
                        dcc.Tab(label="Sous-marin", value="sub", className="tab", selected_className="tab--sel"),
                        dcc.Tab(label="Frégate", value="ship", className="tab", selected_className="tab--sel"),
                    ]),
                    dcc.Graph(id="side", config={"displaylogo": False}),
                    html.Div(id="side-eq"),
                ]),
            ]),
            dcc.Store(id="ping"),
            dcc.Store(id="ref"),
            dcc.Store(id="ia"),
            html.Div(id="work-area", className="", children=[
            html.Div(className="panel", children=[
                html.Div(className="panel-head", children=[
                    html.Div(id="ping-banner", className="banner"),
                    html.Div(className="head-right", children=[tip("section"), dcc.RadioItems(
                        id="section-view", value="tl", className="radio-pills small", options=[
                        {"label": "Pertes TL", "value": "tl"}, {"label": "Rayons", "value": "rays"}]),
                        dcc.RadioItems(id="section-zoom", value="full", className="radio-pills small", options=[
                            {"label": "Colonne entière", "value": "full"}, {"label": "Zoom cible", "value": "zoom"}]),
                        dcc.Checklist(id="section-shadow", value=["on"], className="radio-pills small", options=[
                            {"label": "Zone d'ombre", "value": "on"}]),
                        tip("shadow"),
                    ]),
                ]),
                dcc.Loading(dcc.Graph(id="section", config={"displaylogo": False}), type="circle",
                            color="#fbbf24"),
                eq_box("rayons", "tl", "absorption", "interfaces", "ombre"),
            ]),
            html.Div(id="results", className="panel", children=[
                dcc.Tabs(id="res-tab", value="budget", className="tabs", children=[
                    dcc.Tab(label="Signal reçu", value="signal", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Écran PPI", value="ppi", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Waterfall", value="waterfall", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Image SAS", value="sas", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Bilan sonar", value="budget", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Pertes selon la profondeur", value="depth", className="tab",
                            selected_className="tab--sel"),
                    dcc.Tab(label="Trajets", value="paths", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="Comparaison", value="compare", className="tab", selected_className="tab--sel"),
                    dcc.Tab(label="IA", value="ia", className="tab", selected_className="tab--sel"),
                ]),
                html.Div(id="res-body"),
            ]),
            html.Div(id="busy-msg", className="busy-msg"),
            ]),
            html.Div(className="panel", children=[dcc.Graph(id="profiles", config={"displaylogo": False}),
                                                  eq_box("copernicus", "mackenzie")]),
            html.Div(className="panel method", children=[
                html.Div("Comment c'est calculé", className="card-title pad-title"),
                dcc.Tabs(id="method-tab", value="grille", className="tabs", children=[
                    dcc.Tab(label=lab, value=k, className="tab", selected_className="tab--sel")
                    for k, lab, _ in SECTIONS]),
                html.Div(id="method-body", className="method-body"),
            ]),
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
    Input("p-bottom", "n_clicks"), Input("side", "clickData"), Input("sub-speed", "value"),
    State("sub", "data"), State("mode", "value"), State("ship", "data"), State("scale-tab", "value"),
    prevent_initial_call=True,
)
def update_sub(click, depth, heading, source, n1, n2, n3, n4, zclick=None, speed=None, sub=None, mode="sub",
               ship=None, scale_tab="zoom"):
    sub = dict(sub)
    if speed is not None:
        sub["speed"] = float(speed)
    env = get_env(source)
    trig = ctx.triggered_id
    msg = ""
    if trig == "side" and mode == "sub" and scale_tab == "zoom":       # clic dans la vue zoomée
        ll = zoom_click_latlon(zclick, ship)
        if ll is not None:
            click, trig = {"points": [{"y": ll[0], "x": ll[1]}]}, "map"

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
    Input("ship-aim", "n_clicks"), Input("side", "clickData"),
    State("ship", "data"), State("sub", "data"), State("mode", "value"), State("scale-tab", "value"),
    prevent_initial_call=True,
)
def update_ship(click, heading, source, n_aim, zclick=None, ship=None, sub=None, mode="ship", scale_tab="zoom"):
    ship = dict(ship)
    env = get_env(source)
    trig = ctx.triggered_id
    msg = ""
    if trig == "side" and mode == "ship" and scale_tab == "zoom":      # clic dans la vue zoomée
        ll = zoom_click_latlon(zclick, ship)
        if ll is not None:
            click, trig = {"points": [{"y": ll[0], "x": ll[1]}]}, "map"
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
    Output("map", "figure"), Output("side", "figure"),
    Output("profiles", "figure"), Output("pos", "children"),
    Output("ship-pos", "children"), Output("badge", "children"), Output("map-eq", "children"),
    Output("side-eq", "children"),
    Input("sub", "data"), Input("ship", "data"), Input("layer", "value"), Input("source", "value"),
    Input("scale-tab", "value"), Input("sonar-type", "value"), Input("vds-tow", "value"),
    Input("vds-depth", "value"), Input("tp", "value"),
)
def render(sub, ship, layer, source, tab, kind="coque", tow=300, vds_depth=100, tp=None):
    env = get_env(source)
    info = sub_info(env, sub)
    info_ship = point_info(env, ship["lat"], ship["lon"], FRIGATE.immersion_sonar)
    geo = geometry(ship, sub)


    def fmt(lat, lon):
        return [html.Span(f"{abs(lat):.3f}° {'N' if lat >= 0 else 'S'}"),
                html.Span(f"{abs(lon):.3f}° {'E' if lon >= 0 else 'W'}")]

    towed = None
    if kind == "remorque":
        towed = dict(sonar_position(ship, float(tow or 300)), depth=float(vds_depth or 100), tow=float(tow or 300))
    if tab == "zoom":
        side = zoom_figure(env, sub, ship, geo, towed, tp)
    else:
        side = (ship_view_figure(env, ship, info_ship, towed) if tab == "ship" else side_view_figure(env, sub, info))
    badge = [html.Span("●", className="dot"), env.name]
    return (map_figure(env, layer, sub, ship, geo, towed), side,
            profile_figure(env, sub, info, ship), fmt(sub["lat"], sub["lon"]),
            fmt(ship["lat"], ship["lon"]), badge, eq_box(*LAYER_EQ.get(layer, ())),
            eq_box(*{"zoom": ("geometrie",), "ship": ("houle", "longueur_houle")}.get(tab, ())))


PRESETS = {
    # f0 (kHz), impulsion, durée (ms), bande (Hz), SL (dB), ouverture verticale (°)
    "coque": (7.0, "LFM", 200, 1000, 225, 15),
    "remorque": (1.5, "LFM", 1000, 500, 220, 30),
}


@app.callback(
    Output("f0", "value"), Output("pulse", "value"), Output("tp", "value"), Output("bw", "value"),
    Output("sl", "value"), Output("bwv", "value"), Output("vds-params", "style"),
    Input("sonar-type", "value"), prevent_initial_call=True,
)
def apply_preset(kind):
    f0, pulse, tp, bw, sl, bwv = PRESETS[kind]
    return f0, pulse, tp, bw, sl, bwv, ({} if kind == "remorque" else {"display": "none"})


def thermocline_base(z, c, zmax=400.0):
    """Base de la thermocline : dernière profondeur (dans les zmax premiers mètres) où la célérité baisse
    encore nettement (dc/dz < −0,02 s⁻¹). None si aucune baisse marquée (eau mélangée, typique de l'hiver)."""
    m = np.isfinite(c) & (z <= zmax)
    z, c = z[m], c[m]
    if z.size < 3:
        return None
    g = np.gradient(c, z)
    if g.min() > -0.05:
        return None
    return float(z[np.nonzero(g < -0.02)[0][-1]])


@app.callback(
    Output("f0", "value", allow_duplicate=True),
    Output("pulse", "value", allow_duplicate=True), Output("tp", "value", allow_duplicate=True),
    Output("bw", "value", allow_duplicate=True), Output("tilt", "value"),
    Output("bwv", "value", allow_duplicate=True), Output("vds-depth", "value"), Output("advice-msg", "children"),
    Input("advice-btn", "n_clicks"),
    State("sub", "data"), State("ship", "data"), State("source", "value"), State("sonar-type", "value"),
    State("vds-depth", "value"), State("vds-tow", "value"),
    prevent_initial_call=True,
)
def advise(n, sub, ship, source, kind, vds_depth, vds_tow=300):
    """Réglages conseillés : en cas d'erreur, on l'affiche au lieu d'échouer en silence."""
    try:
        return _advise(n, sub, ship, source, kind, vds_depth, vds_tow)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return (no_update,) * 7 + (html.Div(f"⚠ Réglages conseillés : erreur {type(e).__name__} : {e}",
                                            className="warn-line"),)


def _advise(n, sub, ship, source, kind, vds_depth, vds_tow=300):
    """Réglages conseillés en POURSUITE (position du sous-marin supposée connue), d'après la physique de l'appli."""
    env = get_env(source)
    R = geometry(ship, sub)["dist"]
    z_sub = float(sub["depth"])
    z, T, S = env.profile_at(sub["lat"], sub["lon"])
    c = sound_speed_mackenzie(T, S, z)
    zb = float(env.bathy_at(sub["lat"], sub["lon"]))
    base = thermocline_base(np.asarray(z, float), np.asarray(c, float))
    towed = kind == "remorque"
    lines = []
    new_vds = no_update
    # 1. Énergie qui atteint le sous-marin SANS rebond sur le fond (trajets direct et réfléchi en surface),
    #    calculée par le tracé de rayons de l'appli (faisceau large), pour la coque et pour chaque immersion du remorqué.
    def direct_tl(z_src, tow):
        groups, _ = reaching_paths(env, ship, sub, PingParams(sonar="remorque" if tow else "coque", z_src=z_src,
                                                              tow=tow, n_rays=601))
        E = sum(g["I"] for g in groups if g["nb"] == 0)
        fam = sorted(f"{g['ns']}S{g['nb']}F" for g in groups if g["nb"] == 0)
        return (-10 * np.log10(E) if E > 0 else np.inf), fam
    z_hull = FRIGATE.immersion_sonar
    tl_hull, fam_hull = direct_tl(z_hull, 0.0)
    tow_len = float(vds_tow or 300)
    z_max = int(min(300, max(zb - 20, 10)))
    cands = sorted(set(list(range(20, z_max + 1, 20)) + [z_max]))
    scan = {zv: direct_tl(zv, tow_len) for zv in cands}
    finite = {zv: v for zv, v in scan.items() if np.isfinite(v[0])}
    couche = (f"la base de la thermocline est à ≈ {base:.0f} m" if base is not None
              else "pas de thermocline marquée (eau mélangée)")
    lines.append(f"Sous-marin à {z_sub:.0f} m, à {R / 1000:.2f} km ; {couche}.")
    if finite:
        # meilleure immersion = pertes minimales sur les trajets sans rebond sur le fond
        best = min(finite, key=lambda zv: finite[zv][0])
        tl_best, fam_best = finite[best]
    if np.isfinite(tl_hull) and (not finite or tl_hull <= tl_best + 3.0):
        lines.append(f"Sonar de coque ({z_hull:.0f} m) : le sous-marin est atteint sans rebond sur le fond "
                     f"(trajets {', '.join(fam_hull)}, TL ≈ {tl_hull:.0f} dB). Le sonar de coque convient.")
        if towed and finite:
            new_vds = best
    elif finite:
        why = (f"TL ≈ {tl_hull:.0f} dB, soit {tl_hull - tl_best:.0f} dB de plus" if np.isfinite(tl_hull)
               else "aucun rayon n'atteint le sous-marin sans toucher le fond : zone d'ombre")
        lines.append(f"⚠ Sonar de coque ({z_hull:.0f} m) : {why}. Les rayons se courbent vers l'eau lente.")
        lines.append(f"Remorqué conseillé à {best} m : pertes minimales sans rebond sur le fond, TL ≈ {tl_best:.0f} dB "
                     f"(trajets {', '.join(fam_best)}). Immersions testées de {cands[0]} à {cands[-1]} m."
                     + ("" if towed else " Passez en « Remorqué » puis recliquez ici."))
        if towed:
            new_vds = best
        lines.append("Pertes sans rebond sur le fond selon l'immersion : " + " · ".join(
            f"{zv} m : {scan[zv][0]:.0f} dB" if np.isfinite(scan[zv][0]) else f"{zv} m : ombre"
            for zv in cands[::2] + ([best] if best not in cands[::2] else [])))
    else:
        lines.append(f"⚠ Ni le sonar de coque ni le remorqué (de {cands[0]} à {cands[-1]} m) n'atteignent le sous-marin "
                     "sans rebond sur le fond à cette distance. Rapprochez-vous.")
    z_son = float(new_vds if new_vds is not no_update else (vds_depth or 100)) if towed else FRIGATE.immersion_sonar
    # impulsion
    # 2. Fréquence : compromis absorption (monte avec f, compte 2 fois sur l'aller-retour) / bruit ambiant
    #    (descend avec f, Wenz). Faisceau supposé fixe en degrés : seul ce compromis compte ici.
    zm = 0.5 * (z_sub + (float(new_vds) if (towed and new_vds is not no_update) else
                         (float(vds_depth or 100) if towed else FRIGATE.immersion_sonar)))
    Tm, Sm = float(np.interp(zm, z, T)), float(np.interp(zm, z, S))
    wind = float(wind_from_hs(env.hs_at(sub["lat"], sub["lon"])))
    def merit(f_khz):
        alpha = float(absorption_francois_garrison(f_khz * 1000, Tm, Sm, zm))
        return -2 * alpha * R / 1000.0 - float(wenz_noise_db(f_khz * 1000, wind)[0]), alpha
    grid = np.arange(0.5, 20.01, 0.5)                                 # kHz, pas de limite par type de sonar
    f0 = float(grid[int(np.argmax([merit(f)[0] for f in grid]))])
    m0, a0 = merit(f0)
    def row(f):
        m, al = merit(f)
        return (f"{f:g} kHz : absorption {2 * al * R / 1000:.0f} dB, bruit {float(wenz_noise_db(f * 1000, wind)[0]):.0f} dB/Hz, "
                f"bilan {m - m0:+.0f} dB")
    shown = sorted({1.0, 3.0, f0, 10.0})
    lines.append(f"Fréquence conseillée {f0:g} kHz à {R / 1000:.1f} km. Monter en fréquence augmente l'absorption "
                 f"(comptée à l'aller et au retour) mais baisse le bruit ambiant ; {f0:g} kHz est le meilleur bilan. "
                 "Comparaison : " + " · ".join(row(f) for f in shown) + ". "
                 "Hypothèses : faisceau de même ouverture quelle que soit la fréquence, réverbération non modélisée.")
    bw = int(min(5000, f0 * 1000 / 3) // 50 * 50)                     # la plus large possible : ≈ f0/3 (transducteur)
    tp_max = R / 1500.0 - 0.2
    tp = int(np.clip(0.8 * tp_max, 0.05, 1.0) * 1000 // 50 * 50) if tp_max > 0.06 else 50
    tilt = int(round(np.degrees(np.arctan2(z_sub - z_son, R))))
    lines += [
        f"LFM, bande {bw} Hz (≈ f0/3, le maximum qu'un transducteur émet autour de {f0:g} kHz) : résolution "
        f"c/2B ≈ {1500 / (2 * bw):.2f} m. La bande ne change pas la détection (le bruit reçu augmente comme B, "
        "le gain du filtre adapté aussi) mais affine l'image : on prend la plus large possible.",
        f"Durée {tp} ms : le sous-marin est à {R / 1000:.2f} km ; il faut T < R/c − 0,2 s ≈ "
        f"{max(tp_max, 0) * 1000:.0f} ms pour qu'il ne tombe pas dans la zone aveugle. On prend 80 % (énergie "
        "maximale sans risque)." if tp_max > 0.06 else
        f"Durée {tp} ms (minimum) : le sous-marin est très proche ({R:.0f} m), dans la zone aveugle.",
        f"Site {tilt:+d}° : direction géométrique du sous-marin, arctan(({z_sub:.0f} − {z_son:.0f}) / {R:.0f}).",
        "Ouverture verticale 12° : assez étroite pour gagner en directivité, assez large pour tolérer la "
        "courbure des rayons (réfraction).",
        "Mode poursuite : on suppose la position du sous-marin connue. En veille, on garderait une ouverture "
        "large (20-30°) et un site proche de 0°.",
    ]
    return (f0, "LFM", tp, bw, tilt, 12, new_vds,
            html.Ul([html.Li(t) for t in lines], style={"paddingLeft": "18px", "margin": "6px 0"}))


@app.callback(
    Output("ping", "data"), Output("ping-msg", "children"), Output("ping-audio", "children"),
    Output("res-tab", "value", allow_duplicate=True),
    Input("ping-btn", "n_clicks"),
    State("f0", "value"), State("sl", "value"), State("pulse", "value"), State("tp", "value"),
    State("bw", "value"), State("tilt", "value"), State("bwv", "value"), State("effects", "value"),
    State("sub", "data"), State("ship", "data"), State("source", "value"),
    State("sonar-type", "value"), State("vds-depth", "value"), State("vds-tow", "value"),
    State("sound", "value"),
    prevent_initial_call=True,
)
def do_ping(n, f0, sl, pulse, tp, bw, tilt, bwv, effects, sub, ship, source,
            kind="coque", vds_depth=100, vds_tow=300, sound=("on",)):
    env = get_env(source)
    effects = effects or []
    towed = kind == "remorque"
    p = PingParams(f0=float(f0 or 7) * 1000, SL=float(sl or 225), pulse=pulse,
                   Tp=float(tp or 100) / 1000, B=float(bw or 1000), tilt=float(tilt or 0),
                   bw_v=float(bwv or 15), houle="houle" in effects, bruit="bruit" in effects,
                   sonar=kind, z_src=float(vds_depth or 100) if towed else FRIGATE.immersion_sonar,
                   tow=float(vds_tow or 300) if towed else 0.0)
    src = sonar_position(ship, p.tow)
    geo = geometry(dict(src, heading=ship["heading"]), sub)
    res = run_ping(env, ship, sub, p, geo["aspect"])
    res["env"] = source
    audio = None
    if sound and "on" in sound:
        src_uri, dur = make_audio(res)
        audio = html.Div([
            html.Audio(src=src_uri, autoPlay=True, controls=True, className="audio-player"),
            html.Div(f"{dur:.1f} s · émission à {p.f0 / 1000:g} kHz (après 0,6 s de silence), "
                     + echo_times_text(res["arrivals"], p.Tp)
                     if res["arrivals"] else f"{dur:.1f} s · aucun écho", className="hint")])
    r_blind = 1500.0 * (p.Tp + 0.2)
    warn = (f"⚠ Sous-marin dans la zone aveugle : {geo['dist'] / 1000:.2f} km < {r_blind / 1000:.2f} km "
            f"(c·(T + 0,2 s) avec T = {p.Tp * 1000:.0f} ms). Raccourcissez l'impulsion."
            if geo["dist"] < r_blind else "")
    return store_ping(res), warn, audio, "budget"     # affiche le bilan sonar (équation du sonar) après chaque ping


@app.callback(
    Output("section", "figure"), Output("ping-banner", "children"), Output("res-body", "children"),
    Output("results", "style"),
    Output("work-area", "className"), Output("ping-btn", "children"), Output("ia-btn", "children"),
    Input("ping", "data"), Input("sub", "data"), Input("ship", "data"), Input("source", "value"),
    Input("section-view", "value"), Input("res-tab", "value"), Input("section-zoom", "value"),
    Input("ref", "data"), Input("section-shadow", "value"), Input("ia", "data"),
)
def render_ping(*args, **kw):
    """Affiche le ping, puis retire l'état « calcul en cours » posé au clic (callbacks côté navigateur)."""
    out = list(_render_ping(*args, **kw))
    tab = kw.get("tab", args[5] if len(args) > 5 else None)
    if out[2] is not None:                            # équations de l'onglet, sous la figure
        out[2] = html.Div([out[2], eq_box(*TAB_EQ.get(tab, ()))])
    return (*out, "", "▶  PING", "🧠  Détection IA")


def _render_ping(key, sub, ship, source, view, tab, zoom="full", ref_key=None, shadow_on=("on",), ia_key=None):
    env = get_env(source)
    res = PINGS.get(key) if key else None
    if res is None or res.get("env") != source or not same_geometry(res, ship, sub):
        info_ship = point_info(env, ship["lat"], ship["lon"], FRIGATE.immersion_sonar)
        fig = section_figure(env, ship, sub, geometry(ship, sub), info_ship)
        msg = ("Géométrie modifiée depuis le dernier ping : relancez ▶ PING." if res is not None
               else "Placez la frégate et le sous-marin, réglez l'émission puis lancez ▶ PING.")
        return fig, html.Span(msg, className="banner-muted"), None, {"display": "none"}

    b = res["budget"]
    fig = ping_section_figure(res, sub, view, zoom, bool(shadow_on))
    ideal = res["ideal"]
    det = res["detections"]
    if ideal:
        verdict, tone = ("Écho reçu", "good") if np.isfinite(b["EL"]) else ("Aucun trajet : zone d'ombre", "bad")
    else:
        verdict, tone = (("Sous-marin détecté", "good") if res.get("detected") else ("Non détecté", "bad"))
    prm = res["params"]
    sonar_lbl = (f"Sonar remorqué · {prm['z_src']:.0f} m · {prm['f0'] / 1000:g} kHz"
                 if prm.get("sonar") == "remorque" else f"Sonar de coque · {prm['f0'] / 1000:g} kHz")
    chips = [
        html.Span(verdict, className=f"verdict {tone}"),
        html.Span(sonar_lbl),
        html.Span([f"TL {b['TL']:.1f} dB", tip("TL")]), html.Span([f"TS {b['TS']:.1f} dB", tip("TS")]),
        html.Span([f"EL {b['EL']:.1f} dB", tip("EL")]),
    ]
    if "SE" in b:
        chips += [html.Span([f"RSB sortie {b['snr_out']:.1f} dB", tip("SNR")]),
                  html.Span([f"excès de signal {b['SE']:+.1f} dB", tip("SE")])]
    if ideal:
        chips += [html.Span("bruit non ajouté au signal (bilan théorique)")]
    if not ideal and res.get("detected") and res.get("range_error") is not None:
        err = res["range_error"]
        direct = any(g["ns"] == 0 and g["nb"] == 0 for g in res["eigen"])
        chips.append(html.Span(
            f"détecté à {res['target_detections'][0]['r_km']:.2f} km (vrai : {res['geo']['dist'] / 1000:.2f} km, "
            f"{err:+.0f} m{'' if direct or abs(err) < 100 else ' : écho par le fond'})"))
    banner = html.Div([html.Div(className="chips-row", children=chips),
                       *[html.Div("⚠ " + w, className="warn-line") for w in res.get("warnings", [])]])

    if tab == "budget":
        NL_band = b["NL_spec"] + 10 * np.log10(b["B_eff"])          # bruit ambiant dans la bande
        DT_eq = b["DT"] - b["gain"]                                  # seuil ramené avant filtre adapté
        if "SE" in b:
            ok = b["SE"] > 0
            num = (f"SE = {b['SL']:.0f} − 2×{b['TL']:.1f} + {b['TS']:.1f} − ({NL_band:.1f} − {b['DI']:.1f}) "
                   f"− ({b['DT']:.1f} − {b['gain']:.1f}) = {b['SE']:+.1f} dB")
            verdict_se = ("✅ SE > 0 : l'écho dépasse le seuil, le sous-marin est détectable (Pd ≥ 50 %)." if ok else
                          "❌ SE < 0 : l'écho reste sous le seuil, le sous-marin n'est pas détectable.")
        else:
            ok, num = False, "SE = −∞"
            verdict_se = "❌ Aucun rayon n'atteint le sous-marin (zone d'ombre) : pas d'écho, TL infini."
        se_banner = html.Div(className=f"se-banner {'good' if ok else 'bad'}", children=[
            html.Div("Équation du sonar actif (en dB)", className="se-title"),
            html.Div("SE = SL − 2·TL + TS − (NL − DI) − DT", className="se-eq"),
            html.Div(num, className="se-num"),
            html.Div(verdict_se, className="se-verdict"),
            html.Div("NL : bruit ambiant dans la bande (densité de Wenz + 10·log B). DT : seuil de détection après "
                     "filtre adapté = seuil d'Albersheim − gain de traitement 10·log(B·T).", className="hint"),
        ])
        rows = [("SL · niveau source", f"{b['SL']:.0f} dB re 1 µPa @ 1 m"),
                ("TL · pertes aller (×2 : aller-retour)", f"{b['TL']:.1f} dB"),
                ("TS · index de cible", f"{b['TS']:.1f} dB (aspect {res['geo']['aspect']:.0f}°)"),
                ("EL = SL − 2TL + TS · niveau d'écho", f"{b['EL']:.1f} dB re 1 µPa"),
                ("NL · bruit ambiant dans la bande", f"{NL_band:.1f} dB ({b['NL_spec']:.1f} dB/Hz, vent "
                                                     f"{b['wind']:.1f} m/s, B {b['B_eff']:.0f} Hz)"),
                ("DI · indice de directivité", f"{b['DI']:.1f} dB"),
                ("NL − DI · bruit dans le faisceau", f"{b['NL_B']:.1f} dB"),
                ("Gain de traitement 10 log(B·T)", f"{b['gain']:.1f} dB"),
                ("Seuil d'Albersheim (Pd 50 %, Pfa 1e-6)", f"{b['DT']:.1f} dB"),
                ("DT = Albersheim − gain", f"{DT_eq:+.1f} dB")]
        rows_html = [html.Tr([html.Td(a_), html.Td(v)]) for a_, v in rows]
        rows_html.append(html.Tr(className="se-row", children=[
            html.Td(html.B("SE · excès de signal")),
            html.Td(html.B(f"{b['SE']:+.1f} dB" if "SE" in b else "−∞ (pas d'écho)"))]))
        table = html.Table(className="table", children=rows_html)
        body = html.Div(children=[se_banner, html.Div(className="row", children=[
            html.Div(className="grow", children=[dcc.Graph(figure=ping_budget_figure(res),
                                                           config={"displaylogo": False})]),
            html.Div(className="side", children=[table]),
        ])])
    elif tab == "ppi":
        if "ppi2" not in res:
            out = {}
            for mode in ("raw", "proc"):
                data = ppi_data(res, mode=mode)
                out[mode] = (data, *ppi_image(data, env, res["stamp"].get("source", ship)))
            res["ppi2"] = out
        (d_raw, ax_r, img_r, land_r), (d_proc, ax_p, img_p, land_p) = res["ppi2"]["raw"], res["ppi2"]["proc"]
        f_raw = ppi_figure(res, d_raw, env, ship, sub, ax_r, img_r, land_r, height=520, show_det=False,
                           title="① Brut · enveloppe |x(t)|² reçue, sans traitement")
        f_proc = ppi_figure(res, d_proc, env, ship, sub, ax_p, img_p, land_p, height=520,
                            title="② Traité · filtre adapté + normalisation + CFAR")
        body = html.Div(children=[
            html.Div(className="ppi-pair", children=[
                dcc.Graph(figure=f_raw, config={"displaylogo": False, "scrollZoom": True}),
                dcc.Graph(figure=f_proc, config={"displaylogo": False, "scrollZoom": True}),
            ]),
            ppi_explanation(res, d_raw, d_proc),
        ])
    elif tab == "waterfall":
        body = html.Div(children=[
            html.Div(className="hint pad", children=[
                html.B("Ce que regarde l'opérateur. "),
                "Un seul ping ne suffit pas : on empile les pings successifs. La ligne du haut (t = 0) est le ping que "
                "vous venez de lancer ; en dessous, les pings précédents, quand le sous-marin était plus loin sur sa route "
                "(vitesse réglée dans le panneau Sous-marin). Mêmes objets que l'onglet IA (leurres selon la case "
                "« Ajouter des leurres »). Un sous-marin qui bouge trace une oblique ; une épave, une verticale ; un banc "
                "de poissons dérive et scintille ; le bruit ne laisse pas de trace. Nord au centre (0°), est à droite. "
                "Hypothèses : frégate immobile, propagation du ping actuel reprise pour les pings précédents, pas "
                "d'effet Doppler. Cliquer sur la légende pour afficher la vérité."]),
            dcc.Loading(dcc.Graph(id="wf-graph", config={"displaylogo": False})),
            html.Div(id="wf-info", className="hint pad"),
        ])
    elif tab == "sas":
        if "sas" not in res:
            res["sas"] = sas_for_ping(res)
        sa = res["sas"]
        if sa is None:
            body = html.Div("Aucun trajet n'atteint le sous-marin pour ce ping : il n'y a rien à imager.",
                            className="paths hint")
        else:
            c = sa["cands"][0]["sas"]
            warn_cw = ([html.Div(
                f"⚠ Ping CW de {sa['sig']['Tp'] * 1000:.0f} ms : en distance (direction du sonar), la résolution reste "
                f"de {c['res_r']:.0f} m, même en SAS. Le SAS n'affine que la direction perpendiculaire. Le sous-marin "
                "est donc étalé en une longue barre dans l'axe de visée. Passez en LFM pour voir sa forme.",
                className="warn-line")] if sa["sig"]["pulse"] == "CW" else [])
            g = sa["geo"]
            def where(z):
                return ("reflet surface" if z < -5 else "reflet fond" if z > g["z_bottom"] + 5 else "dans l'eau")
            rows = [html.Tr([html.Th(h) for h in ("écho", "niveau", "pics vus par l'antenne verticale",
                                                  "profondeur estimée")])]
            for k, e in enumerate(g["echoes"], 1):
                pk = " · ".join(f"{z:.0f} m ({where(z)})" for _, z, _ in e["peaks"][:3])
                rows.append(html.Tr([html.Td(str(k)), html.Td(f"{e['db']:.0f} dB"), html.Td(pk),
                                     html.Td(html.B(f"{e['z_est']:.0f} m") if e["direct"] else "— (aucun pic dans l'eau)")]))
            body = html.Div(children=[*warn_cw,
                html.Div(className="hint pad", children=[
                    html.B("SAS (sonar à antenne synthétique). "),
                    "Le porteur avance en ligne droite et émet un ping tous les "
                    f"{c['D'] / 2:.1f} m ({c['n']:.0f} pings sur {c['L_sa']:.0f} m). On additionne ensuite tous les "
                    "pings en tenant compte de leur phase, comme si l'antenne mesurait "
                    f"{c['L_sa']:.0f} m. Hypothèses : trajectoire parfaite, sous-marin immobile."]),
                html.Div(className="ppi-pair", children=[
                    dcc.Graph(figure=sas_map_figure(sa, sub["heading"], raw=True,
                                                    title="① Données brutes, avant focalisation (pings avec bruit)"),
                              config={"displaylogo": False}),
                    dcc.Graph(figure=sas_map_figure(sa, sub["heading"],
                                                    title="② Image SAS focalisée par rétroprojection (vue de dessus)"),
                              config={"displaylogo": False}),
                ]),
                ia_inputs_box(sa["cands"][0], g["z_true"]),
                html.Div(className="hint pad", children=[
                    html.B("Ces deux images servent à comprendre ; elles ne sont pas données à l'IA (cadre cyan "
                           "ci-dessus). "),
                    html.B("Les deux images ont les mêmes axes (Est / Nord, centrés sur le sous-marin), la même "
                           "échelle de couleur et le même contour en pointillés. "),
                    html.B("① Brut. "),
                    "Ce que mesure chaque ping seul, avec le bruit : la distance des échos, mais pas leur position "
                    "le long de la route, car le faisceau fait " + f"{c['beam_m']:.0f} m de large à cette distance. "
                    "L'écho du sous-marin est donc étalé en longues bandes perpendiculaires à la visée. ",
                    html.B("② Traité. "),
                    "L'addition des pings en phase concentre l'énergie : précision de "
                    f"{c['res_r']:.2g} m en distance × {c['res_az']:.1f} m le long de la route. L'écho gagne environ "
                    f"{10 * np.log10(0.73 * c['n']):.0f} dB, le bruit non. Même échelle de couleur : 0 dB = bruit "
                    "moyen, blanc = 30 dB au-dessus (le sous-marin est saturé, pour que le bruit reste visible). "
                    "Pointillés : contour réel du sous-marin. Les copies décalées dans l'axe de visée viennent des "
                    "trajets multiples (un écho qui a rebondi revient plus tard, donc paraît plus loin)."]),
                html.Div(className="row", children=[
                    html.Div(className="grow", children=[dcc.Graph(figure=sas_depth_figure(sa),
                                                                   config={"displaylogo": False})]),
                    html.Div(className="side", children=[html.Div(className="hint pad", children=[
                        html.B("③ Profondeur estimée. "),
                        "Une antenne verticale (hydrophones tous les λ/2 sur 6 m) « regarde » dans toutes les "
                        "directions en site, du haut vers le bas. Chaque trajet de l'écho arrive avec son propre "
                        "angle, donc fait son propre pic (courbes).",
                        html.Br(), html.Br(),
                        "Le trajet direct donne un pic dans l'eau : c'est la vraie profondeur. Le reflet en surface "
                        "arrive EN MÊME TEMPS (miroir de Lloyd) mais par au-dessus : son pic semble venir d'au-dessus "
                        "de la surface. Un reflet sur le fond semble venir de sous le fond. On retient donc le pic "
                        "le plus fort situé entre la surface et le fond.",
                        html.Br(), html.Br(),
                        "Limite : si les deux pics sont plus proches que la résolution de l'antenne (≈ λ / 6 m, "
                        "soit 2° à 7 kHz), ils se confondent. C'est le cas d'un sous-marin très près de la surface "
                        "ou très loin.",
                        html.Br(), html.Br(),
                        html.B(f"Vérité : sous-marin à {g['z_true']:.0f} m, fond à {g['z_bottom']:.0f} m."),
                    ]), html.Table(className="table", children=rows)]),
                ]),
            ])
    elif tab == "depth":
        ref = PINGS.get(ref_key) if ref_key else None
        fig_d = tl_depth_figure(res, sub, ref, "référence")
        body = html.Div(className="row", children=[
            html.Div(className="grow", children=[dcc.Graph(figure=fig_d, config={"displaylogo": False})]),
            html.Div(className="side", children=[html.Div(className="hint pad", children=[
                html.P("À la distance du sous-marin, ce graphique montre où le son arrive selon la profondeur. "
                       "Plus la courbe est à gauche, plus les pertes sont faibles : la profondeur est « éclairée ». "
                       "Les bosses vers la droite sont des zones d'ombre, où un sous-marin peut se cacher."),
                html.P("Les rayons se courbent toujours vers la célérité minimale (pointillés bleus). Autour de "
                       "ce minimum, ils oscillent comme dans un guide d'onde : à une distance donnée, ils se "
                       "concentrent à certaines profondeurs et en laissent d'autres vides."),
                html.P("Si une référence est figée, elle apparaît en pointillés gris."),
            ])]),
        ])
    elif tab == "ia":
        a = IA.get(ia_key) if ia_key else None
        body = ia_body(a if a is not None and a.get("ping") == key else None)
    elif tab == "compare":
        body = compare_body(PINGS.get(ref_key) if ref_key else None, res, sub)
    elif tab == "paths":
        head = html.Tr([html.Th("Arrivée (s)"), html.Th("Niveau (dB)"), html.Th("Aller"), html.Th("Retour")])
        trs = [html.Tr([html.Td(f"{a['t']:.4f}"), html.Td(f"{a['level']:.1f}"),
                        html.Td(a["aller"]), html.Td(a["retour"])]) for a in res["arrivals"][:15]]
        body = html.Div(className="paths", children=[
            html.Div("Chaque écho combine un trajet aller et un trajet retour. "
                     "Notation : nS mF = n réflexions en surface, m sur le fond.", className="hint"),
            html.Table(className="table", children=[head, *trs])])
    else:
        body = dcc.Graph(figure=ping_signal_figure(res), config={"displaylogo": False})
    return fig, banner, body, {}


IA: "OrderedDict[str, dict]" = OrderedDict()


def ia_body(a):
    if a is None:
        return html.Div(className="paths hint", children="Lancez un ping, puis cliquez sur « 🧠 Détection IA ».")
    cands, objs = a["cands"], a["objects"]
    cards = []
    if "error" in a:
        cards.append(html.Div(a["error"], className="warn-line"))
    sig = a["sig"]
    if sig["pulse"] == "CW":
        res_m = 1500.0 * sig["Tp"] / 2.0
        cards.append(html.Div(
            f"⚠ Ping CW de {sig['Tp'] * 1000:.0f} ms : résolution en distance ≈ {res_m:.0f} m, du même ordre que la "
            "coque (100 m). L'écho est une tache sans forme : sous-marin et épave sont indiscernables. "
            "Relancez en LFM (sonar de coque LFM ou remorqué) pour une vraie classification.", className="warn-line"))
    subs = [c for c in cands if c.get("pred") == IA_SUB]
    truth_sub = next((o for o in objs if o["kind"] == IA_SUB), None)
    hit = [c for c in cands if c["truth"] == IA_SUB]
    if "error" not in a:
        verdict = (f"Sous-marin signalé : candidat {cands.index(subs[0]) + 1}" if subs else "Aucun sous-marin signalé")
        cards.append(html.Div(className="ia-verdict", children=[
            html.Div("Verdict de la chaîne", className="kpi-label"),
            html.Div(verdict, className="ia-prob " + ("good" if subs else "bad"), style={"fontSize": "20px"}),
            html.Div(f"{len(cands)} écho(s) retenu(s) par l'étage 1, classés par l'étage 2. "
                     + (f"Décision de Neyman-Pearson : « sous-marin » si P(sous-marin) ≥ {a['thr']:.2f}, seuil "
                        f"réglé pour {a.get('pfa', 0.05) * 100:.0f} % de fausses alarmes sur le jeu de test ; sinon "
                        "la plus probable des autres classes." if a.get("thr") is not None
                        else "Pas encore d'évaluation : classe la plus probable."), className="ia-text small")]))
    # vérité
    info = []
    if truth_sub is None:
        info.append("Sous-marin : aucun trajet ne l'atteint (invisible pour ce ping)")
    else:
        info.append(f"Sous-marin : {truth_sub['snr']:.0f} dB à {truth_sub['r'] / 1000:.1f} km"
                    + (" (ramené à 55 dB, haut de la plage d'entraînement)" if truth_sub["capped"] else "")
                    + (" · trouvé par l'étage 1" if hit else " · MANQUÉ par l'étage 1"))
    dec = [o for o in objs if o["kind"] != IA_SUB]
    info.append(f"Leurres visibles : {len(dec)}" + (" · " + ", ".join(
        f"{IA_CLASSES[o['kind']]} {o['snr']:.0f} dB" for o in dec) if dec else ""))
    if a["sig"].get("noise_added"):
        info.append("Ping sans bruit : bruit ambiant réel ajouté pour l'analyse")
    if a.get("ckpt"):
        info.append(f"Modèle : {Path(a['ckpt']).parent.name} · AUC sous-marin (val) {a.get('val_auc', float('nan')):.3f}")
    cards.append(html.Div(className="ia-verdict", children=[html.Div("Vérité terrain", className="kpi-label"),
                                                            *[html.Div(i, className="ia-text small") for i in info]]))
    # tableau des candidats
    head = html.Tr([html.Th(h) for h in ("#", "relèvement", "distance", "niveau", "profondeur estimée / fond",
                                         "prédiction", "P(sous-marin)", "pourquoi", "vérité")])
    thr = a.get("thr")

    def why(c):
        """La raison de la décision, en clair (seuil de Neyman-Pearson ou classe la plus probable)."""
        if "probs" not in c or c.get("pred") is None:
            return "—"
        p = c["probs"]
        best = max(range(len(p)), key=lambda k: p[k])
        if thr is None:
            return f"classe la plus probable ({p[best] * 100:.0f} %)"
        if c["pred"] == IA_SUB:
            return (f"P(sous-marin) {p[IA_SUB]:.2f} ≥ seuil {thr:.2f}"
                    + (f", alors que {IA_CLASSES[best]} est plus probable ({p[best] * 100:.0f} %)" if best != IA_SUB else ""))
        return f"P(sous-marin) {p[IA_SUB]:.2f} < seuil {thr:.2f} ; {IA_CLASSES[c['pred']]} {p[c['pred']] * 100:.0f} %"

    rows = []
    for i, c in enumerate(cands, 1):
        pred = IA_CLASSES[c["pred"]] if c.get("pred") is not None else "—"
        ok = c.get("pred") == c["truth"] if c.get("pred") is not None else None
        if c.get("ghost"):
            ok = None                     # écho fantôme du sous-marin : ni bonne ni mauvaise réponse
        rows.append(html.Tr([html.Td(str(i)), html.Td(f"{c['brg']:.0f}°"), html.Td(f"{c['r'] / 1000:.2f} km"),
                             html.Td(f"{c['db']:.0f} dB"),
                             html.Td(f"{c['z_est']:.0f} m / {c['z_bottom']:.0f} m" if "z_est" in c else "—"),
                             html.Td(pred),
                             html.Td(f"{c['probs'][IA_SUB]:.2f}" if "probs" in c else "—"),
                             html.Td(why(c), className="small"),
                             html.Td(("écho fantôme du sous-marin (" + c["sub_path"] + ")" if c.get("ghost") else
                                      IA_CLASSES[c["truth"]] + ("" if ok is None else (" ✓" if ok else " ✗"))),
                                     title="Trajets multiples : le même sous-marin renvoie un écho par trajet "
                                           "(direct, rebond en surface, rebond au fond). Un trajet plus long revient "
                                           "plus tard, donc paraît plus loin, et plus faible." if c.get("ghost") else None)]))
    table = html.Table(className="table", children=[head, *rows]) if cands else html.Div(
        f"L'étage 1 n'a trouvé aucun écho au-dessus du seuil CFAR ({a['sig'].get('det_db', 0):.1f} dB).", className="hint")
    return html.Div(children=[
        html.Div(className="ia-cards", children=cards),
        html.Div(className="hint pad", children=[
            html.B("Chaîne à deux étages, comme un vrai sonar. "),
            "① Le CFAR repère les échos qui dépassent le bruit (question : « y a-t-il quelque chose ? »). "
            "② Pour chaque écho, une vignette haute résolution (32° × 256 m, cases de 4 m) est donnée au CNN, "
            "qui dit quel objet l'a produit : bruit, sous-marin, épave ou banc de poissons (question : « quoi ? »). "
            "Carrés numérotés = candidats (couleur = classe prédite) ; petites croix = vérité."]),
        dcc.Graph(figure=ia2_screen_figure(a), config={"displaylogo": False}),
        html.Div(className="pad", children=table),
        *([html.Div(className="hint pad", children=[
            html.B("Écho fantôme. "),
            "Le même sous-marin renvoie un écho par trajet : direct, rebond en surface, rebond au fond. Un trajet "
            "plus long revient plus tard, donc l'écho paraît plus loin, dans la même direction, et plus faible. "
            "Ce n'est pas un second sous-marin : le classer « banc » ou « sous-marin » n'est ni juste ni faux. "
            "Sa profondeur estimée trahit le rebond : sous le fond (rebond au fond) ou au-dessus de la surface "
            "(rebond en surface)."])] if any(c.get("ghost") for c in cands) else []),
        *([html.Div(className="ia-inputs", children=[
            html.Div("🧠 Données utilisées par l'IA : entrée 1, vignette PPI de chaque candidat", className="ia-inputs-title"),
            html.Div(className="hint", children=[
                html.B("② Étage 2 · vignettes : "),
                "distance en horizontal (±128 m), relèvement en vertical (±16°). Un sous-marin = un écho long "
                "(sa coque) avec quelques points forts (avant, kiosque, arrière) ; une épave = quelques points "
                "irréguliers, plus courte ; un banc = un nuage étalé et granuleux. Les barres donnent les probabilités. "
                + ("Le réseau reçoit aussi, pour chaque candidat, une vignette SAS idéalisée (entrée 2, visible "
                   "dans l'onglet « Image SAS »)." if "sas" in checkpoint_inputs() else "")
                + (" Et la profondeur estimée (entrée 3)." + "".join(
                    f" Candidat {i} : {c['z_est']:.0f} m." for i, c in enumerate(cands, 1) if "z_est" in c)
                   if "depth" in checkpoint_inputs() else "")]),
            dcc.Graph(figure=ia2_patches_figure(a), config={"displaylogo": False})])] if cands else []),
        *([html.Div(className="hint pad", children=[
            html.B("③ Pour comparer : image SAS focalisée par rétroprojection (non utilisée par l'IA). "),
            "Cette image complète n'est pas donnée au réseau : il reçoit une vignette SAS idéalisée, calculée plus "
            "vite (onglet « Image SAS »). À gauche, la même vignette PPI à la même échelle "
            "(128 m × 128 m) ; à droite, ce que donnerait un SAS : le porteur avance en ligne droite, émet un ping tous "
            "les D/2 mètres et additionne les échos en phase. La résolution le long de la route devient D/2, "
            "quelle que soit la distance : la coque apparaît en longueur ET en largeur, même vue de profil. "
            "Hypothèses : trajectoire parfaite, cible immobile. Le SAS sert surtout à courte portée "
            "(chasse aux mines), parce qu'il faut avancer lentement pendant l'acquisition."]),
           dcc.Graph(figure=ia2_sas_figure(a), config={"displaylogo": False})]
          if any("sas" in c for c in cands) else []),
    ])


@app.callback(
    Output("ia", "data"), Output("res-tab", "value"), Output("ia-msg", "children"),
    Input("ia-btn", "n_clicks"), State("ping", "data"), State("ia-decoys", "value"), State("ia-pfa", "value"),
    prevent_initial_call=True,
)
def do_ia(n, key, decoys, pfa=0.05):
    res = PINGS.get(key) if key else None
    if res is None:
        return no_update, no_update, "Lancez d'abord un ping."
    a = analyse2(res, decoys=bool(decoys), seed=scene_seed(key), pfa=float(pfa or 0.05))
    a["ping"] = key
    ia_key = uuid.uuid4().hex
    IA[ia_key] = a
    while len(IA) > 4:
        IA.popitem(last=False)
    subs = [i + 1 for i, c in enumerate(a["cands"]) if c.get("pred") == IA_SUB]
    msg = a.get("error", "") or (f"{len(a['cands'])} écho(s) · sous-marin : candidat {subs[0]}" if subs
                                  else f"{len(a['cands'])} écho(s) · aucun sous-marin")
    return ia_key, "ia", msg


def compare_body(ref, cur, sub):
    if ref is None:
        return html.Div(className="paths", children=[html.Div(className="hint", children=[
            "Pas encore de référence. Pour comparer deux situations (par exemple novembre et août) :",
            html.Ol([html.Li("lancez un ping dans la première situation ;"),
                     html.Li("cliquez sur « 📌 Figer comme référence » (sous le bouton PING) ;"),
                     html.Li("changez d'environnement (ou de réglage) et relancez ▶ PING ;"),
                     html.Li("revenez sur cet onglet : les deux pings sont superposés.")])])])
    def lab(res):
        prm = res["params"]
        son = (f"remorqué {prm['z_src']:.0f} m" if prm.get("sonar") == "remorque" else "coque")
        return f"{SOURCES.get(res.get('env'), '')} · {son}"

    lab_r, lab_c = lab(ref), lab(cur)
    if lab_r == lab_c:
        lab_r, lab_c = lab_r + " (réf.)", lab_c + " (courant)"
    br, bc = ref["budget"], cur["budget"]
    rows = [("Pertes TL aller (dB)", br["TL"], bc["TL"]), ("Index de cible TS (dB)", br["TS"], bc["TS"]),
            ("Niveau d'écho EL (dB)", br["EL"], bc["EL"])]
    if "SE" in br and "SE" in bc:
        rows += [("Bruit dans la bande (dB)", br["NL_B"], bc["NL_B"]), ("Excès de signal SE (dB)", br["SE"], bc["SE"])]
    rows.append(("Célérité à la source (m/s)", ref["method"]["c_src"], cur["method"]["c_src"]))

    def fmt(v):
        return "—" if v is None or not np.isfinite(v) else f"{v:.1f}"

    head = html.Tr([html.Th(""), html.Th(lab_r), html.Th(lab_c), html.Th("Écart")])
    trs = [html.Tr([html.Td(a), html.Td(fmt(x)), html.Td(fmt(y)),
                    html.Td(f"{y - x:+.1f}" if np.isfinite(x) and np.isfinite(y) else "—")]) for a, x, y in rows]
    same = (abs(ref["geo"]["dist"] - cur["geo"]["dist"]) < 1 and
            abs(ref["stamp"]["sub"]["depth"] - cur["stamp"]["sub"]["depth"]) < 0.1)
    warn = []
    if MCM.get("cnn_missing"):
        warn.append("⚠ CNN pas encore entraîné (data/mines/runs/cnn/best.pth absent) : classification par règles. "
                    "Lancer ml/mines_generate.py puis ml/mines_cnn.py.") if same else [html.Div("⚠ La géométrie (distance ou immersion) diffère entre les deux pings : "
                                     "l'écart ne vient pas seulement de l'environnement.", className="warn-line")]
    return html.Div(children=[
        dcc.Graph(figure=compare_figure(ref, cur, lab_r, lab_c, sub["depth"]), config={"displaylogo": False}),
        html.Div(className="paths", children=[html.Table(className="table", children=[head, *trs]), *warn]),
    ])


@app.callback(Output("sonar-hint", "children"),
              Input("sonar-type", "value"), Input("pulse", "value"), Input("tp", "value"), Input("bw", "value"),
              Input("f0", "value"), Input("vds-depth", "value"))
def sonar_summary(kind, pulse, tp, bw, f0, vds_depth):
    """Résumé des réglages quand ils sont repliés (mode « Sous-marin »)."""
    son = f"remorqué à {vds_depth or 100:g} m" if kind == "remorque" else "de coque"
    imp = f"LFM {tp or 0:g} ms · {bw or 0:g} Hz" if pulse == "LFM" else f"CW {tp or 0:g} ms"
    return [html.B(f"Sonar {son} · {f0 or 0:g} kHz · {imp}"), html.Br(),
            "Pour modifier : choisissez « Frégate » dans « Placer sur la carte »."]


@app.callback(Output("sub-panel", "style"), Output("ship-panel", "style"), Output("sonar-settings", "style"),
              Output("sonar-hint", "style"), Input("mode", "value"))
def toggle_panels(mode):
    """Réglages du sous-marin OU de la frégate et de son sonar, selon l'objet choisi."""
    hide = {"display": "none"}
    return (hide, {}, {}, hide) if mode == "ship" else ({}, hide, hide, {})


# Lecture forcée côté navigateur : si la lecture automatique est bloquée, on le dit.
# Retour immédiat au clic (sans attendre le serveur) : la zone de résultats est grisée,
# un message indique que le calcul tourne, le bouton change de texte. render_ping remet tout en place.
app.clientside_callback(
    """
    function(n) {
        if (!n) { return window.dash_clientside.no_update; }
        return ['busy', '⏳  Calcul du ping…', 'Calcul du ping en cours (tracé de rayons, signal, CFAR)…'];
    }
    """,
    Output("work-area", "className", allow_duplicate=True), Output("ping-btn", "children", allow_duplicate=True),
    Output("busy-msg", "children", allow_duplicate=True),
    Input("ping-btn", "n_clicks"), prevent_initial_call=True,
)

app.clientside_callback(
    """
    function(n, ping) {
        if (!n || !ping) { return window.dash_clientside.no_update; }
        return ['busy', '⏳  Analyse IA…', 'Analyse IA en cours (CFAR puis classification des vignettes)…'];
    }
    """,
    Output("work-area", "className", allow_duplicate=True), Output("ia-btn", "children", allow_duplicate=True),
    Output("busy-msg", "children", allow_duplicate=True),
    Input("ia-btn", "n_clicks"), State("ping", "data"), prevent_initial_call=True,
)

app.clientside_callback(
    """
    function(children) {
        return new Promise(function(resolve) {
            setTimeout(function() {
                var a = document.querySelector('#ping-audio audio');
                if (!a) { resolve(''); return; }
                a.volume = 1.0;
                var p = a.play();
                if (p && p.then) {
                    p.then(function() { resolve(''); })
                     .catch(function(e) {
                        resolve('🔇 Le navigateur a bloqué la lecture automatique : cliquez sur ▶ dans le lecteur ' +
                                'ci-dessus (ou autorisez le son pour 127.0.0.1 dans les réglages du site).');
                     });
                } else { resolve(''); }
            }, 150);
        });
    }
    """,
    Output("audio-status", "children"),
    Input("ping-audio", "children"),
    prevent_initial_call=True,
)


def scene_seed(key):
    """Graine des leurres, fixée par le ping : l'onglet IA et le waterfall voient la même scène."""
    return int(str(key)[:8], 16) % (2 ** 31) if key else 0


@app.callback(
    Output("wf-graph", "figure"), Output("wf-info", "children"),
    Input("wf-graph", "id"), Input("ia-decoys", "value"), State("ping", "data"),
)
def do_waterfall(_id, decoys, key):
    res = PINGS.get(key) if key else None
    if res is None:
        return no_update, "Lancez d'abord un ping."
    speed = float(res["stamp"]["sub"].get("speed", 0.0))
    w = waterfall(res, speed_kn=speed, decoys=bool(decoys), seed=scene_seed(key))
    sub = next((o for o in w["truth"] if o["kind"] == 1), None)
    if sub is not None:
        db = (sub["brg"][-1] - sub["brg"][0] + 180.0) % 360.0 - 180.0
        dr = sub["r"][-1] - sub["r"][0]
        info = (f"{len(w['t'])} pings, un toutes les {w['pri']:.0f} s (PRI = 2R/c + 1 s, portée {w['R'] / 1000:.1f} km), "
                f"soit {-w['t'][0] / 60:.1f} min d'historique. Sous-marin : cap {w['heading']:.0f}°, "
                f"{w['speed_kn']:.0f} nœuds. Pendant ce temps, son relèvement a varié de {db:+.1f}° et sa distance "
                f"de {dr:+.0f} m." + (" À 0 nœud, il trace une verticale, comme une épave." if speed == 0 else ""))
    else:
        info = "Aucun écho du sous-marin sur ce ping (zone d'ombre) : seuls les leurres apparaissent."
    return waterfall_figure(w), info


app.clientside_callback(
    """
    function(children) {
        return new Promise(function(resolve) {
            setTimeout(function() {
                var a = document.querySelector('#mcm-audio audio');
                if (!a) { resolve(''); return; }
                a.volume = 1.0;
                var p = a.play();
                if (p && p.then) {
                    p.then(function() { resolve(''); }).catch(function(e) {
                        resolve('🔇 Lecture automatique bloquée : cliquez sur ▶ dans le lecteur ci-dessus.');
                    });
                } else { resolve(''); }
            }, 150);
        });
    }
    """,
    Output("mcm-audio-status", "children"),
    Input("mcm-audio", "children"),
    prevent_initial_call=True,
)


@app.callback(
    Output("ref", "data"), Output("ref-msg", "children"),
    Input("ref-btn", "n_clicks"), Input("ref-clear", "n_clicks"), State("ping", "data"),
    prevent_initial_call=True,
)
def set_reference(n_set, n_clear, key):
    if ctx.triggered_id == "ref-clear":
        return None, ""
    res = PINGS.get(key) if key else None
    if res is None:
        return no_update, "Lancez d'abord un ping."
    REF_KEYS.clear()
    REF_KEYS.add(key)  # la référence n'est jamais évincée du cache
    son = "remorqué" if res["params"].get("sonar") == "remorque" else "coque"
    return key, f"Référence : {SOURCES.get(res.get('env'), '')} · sonar {son} · TL {res['budget']['TL']:.1f} dB"


def ppi_explanation(res, d_raw, d_proc):
    """Chaîne de traitement de l'écran PPI, chiffrée pour le ping courant."""
    raw, p = res["raw"], res["params"]
    fs, Tp, B = raw["fs"], raw["Tp"], raw["B_eff"]
    n_pulse = res["method"]["n_pulse"]
    g_th = 10 * np.log10(fs * Tp)
    s_raw, s_mf = d_raw["info"]["snr_peak"], d_proc["info"]["snr_peak"]
    ip = d_proc["info"]
    N = 2 * int(1.0 * fs)
    alpha_db = 10 * np.log10(N * (1e-6 ** (-1.0 / N) - 1))
    res_m = 1500 * Tp / 2 if p["pulse"] == "CW" else 1500 / (2 * p["B"])
    noisy = not res["ideal"]

    def step(num, title, lines, tone=""):
        return html.Div(className=f"step {tone}", children=[
            html.Div([html.Span(num, className="step-num"), html.Span(title, className="step-title")],
                     className="step-head"),
            *[html.P(l) for l in lines]])

    steps = [
        step("0", "Formation de voies", [
            f"L'antenne forme 360 faisceaux de 1°. Chacun privilégie une direction : un écho reçu à "
            f"Δφ de l'axe est atténué de 2 × 3·(Δφ / {p['bw_h'] / 2:.0f}°)² dB (aller-retour, diagramme "
            f"gaussien d'ouverture {p['bw_h']:.0f}°). C'est pour cela que l'écho forme un arc.",
            "Le bruit, lui, arrive de partout : il est différent dans chaque faisceau."]),
        step("①", "Brut : on n'enlève rien", [
            f"On affiche l'enveloppe |x(t)|² du signal reçu, échantillonné à fe = {fs:.0f} Hz. Le bruit "
            f"occupe toute cette bande, et l'écho est étalé sur la durée de l'impulsion ({Tp * 1000:.0f} ms, "
            f"soit {1500 * Tp / 2:.0f} m à l'écran).",
            (f"RSB au pic de l'écho : {s_raw:.1f} dB." if s_raw is not None else
             "Cas idéal : pas de bruit, seul l'écho apparaît.")]),
        step("②a", "Filtre adapté : réduire le bruit", [
            f"On corrèle chaque faisceau avec la réplique de l'impulsion émise "
            f"({'CW' if p['pulse'] == 'CW' else 'LFM'}, {n_pulse} échantillons) : "
            "y(t) = (1/Es) ∫ x(u) s*(u − t) du. L'écho, qui ressemble à la réplique, s'additionne "
            "en phase ; le bruit, qui ne lui ressemble pas, s'additionne au hasard.",
            f"Gain théorique sur un bruit blanc : 10 log(fe·T) = {g_th:.1f} dB"
            + (f" ; mesuré ici : {s_mf - s_raw:.1f} dB (RSB pic {s_mf:.1f} dB)." if s_raw is not None else "."),
            f"Résolution en distance : {res_m:.1f} m "
            f"({'c·T/2' if p['pulse'] == 'CW' else 'c/2B : compression d’impulsion'})."]),
        step("②b", "Normalisation : rendre le fond uniforme", [
            ("Pour chaque case, on estime le bruit local par la moyenne de "
             f"{ip['n_train']} cases de part et d'autre (≈ {ip['win_train_m']:.0f} m), en sautant "
             f"{ip['n_guard']} cases de garde (≈ {ip['win_guard_m']:.0f} m) pour ne pas compter l'écho "
             "lui-même. On divise par cette estimation : l'écran affiche le RSB local en dB, fond ≈ 0 dB."
             if noisy and ip.get("normalized") else
             "Sans bruit, il n'y a rien à normaliser : on affiche la sortie du filtre adapté."),
            "Ce n'est pas un gain supplémentaire : le bruit n'est pas supprimé, il est rendu homogène. "
            "C'est indispensable quand le niveau de fond varie (trafic dans une direction, réverbération)."]),
        step("②c", "Seuil CFAR : décider", [
            f"Une case est déclarée « détection » si elle dépasse α × bruit local, avec "
            f"α = N (Pfa^(−1/N) − 1) = {alpha_db:.1f} dB pour Pfa = 10⁻⁶ (N = {N} cellules sur l'A-scan).",
            "Les carrés verts sont ces détections, sur le faisceau pointé vers le sous-marin.",
        ], tone="last"),
    ]
    note = html.Div(className="hint pad", children=(
        "Cochez « Bruit ambiant » puis relancez le ping : la différence entre les deux écrans apparaît "
        "surtout en présence de bruit." if not noisy else
        "À retenir : on ne « filtre » pas le bruit au sens d'un filtre passe-bas ; on maximise le contraste "
        "écho/bruit (filtre adapté), puis on compare chaque case à son voisinage (normalisation, CFAR)."))
    return html.Div(className="steps-wrap", children=[html.Div(className="steps", children=steps), note])


@app.callback(Output("method-body", "children"), Input("method-tab", "value"), Input("ping", "data"))
def render_method(tab, key):
    text = dict((k, t) for k, _, t in SECTIONS)[tab]
    md = dcc.Markdown(text, mathjax=True, className="md")
    if tab != "grille":
        return md
    res = PINGS.get(key) if key else None
    if res is None or "method" not in res:
        return html.Div(className="method-grid", children=[
            md, html.Div(className="hint pad", children="Lancez un ping pour voir la grille réellement utilisée "
                                                        "(nombre de rayons, pas, taille des cellules) et un zoom autour du sous-marin.")])
    m = res["method"]
    rows = [
        ("Émetteur", (f"sonar remorqué à {res['params']['z_src']:.0f} m, {res['params']['tow']:.0f} m derrière "
                      "la frégate" if res["params"].get("sonar") == "remorque"
                      else f"sonar de coque à {res['params']['z_src']:.0f} m")),
        ("Coupe", f"{m['rmax'] / 1000:.2f} km × {m['zmax']:.0f} m, bathymétrie en {m['n_section']} points"),
        ("Rayons", f"{m['n_rays']} rayons de −85° à +85° (Δθ = {170 / (m['n_rays'] - 1):.2f}°)"),
        ("Intégration", f"RK2, pas Δs = {m['ds']:.1f} m, {m['n_steps']} pas au maximum"),
        ("Grille TL", f"{m['nr']} × {m['nz']} cellules de {m['dr']:.1f} m × {m['dz']:.2f} m"),
        ("Lissage", "gaussien, σ = 1,2 cellule"),
        ("Fenêtre cible", f"±{m['wr']:.0f} m en distance × ±{m['wz']:.1f} m en profondeur"),
        ("Célérité à la source", f"{m['c_src']:.1f} m/s (λ = {m['c_src'] / res['params']['f0'] * 100:.1f} cm)"),
        ("Absorption à f₀", f"{m['alpha']:.3f} dB/km"),
        ("Échantillonnage", f"fe = {m['fs']:.0f} Hz en bande de base, impulsion de {m['n_pulse']} échantillons"),
    ]
    table = html.Table(className="table", children=[html.Tr([html.Td(a), html.Td(v)]) for a, v in rows])
    zoom = dcc.Graph(figure=grid_zoom_figure(res, res["stamp"]["sub"]), config={"displaylogo": False})
    return html.Div(className="method-grid", children=[
        md, html.Div(children=[html.Div("Dernier ping : paramètres de calcul", className="card-title"),
                               table, zoom])])


# ---------------------------------------------------------------------------
# Chasse aux mines : callbacks
# ---------------------------------------------------------------------------
@app.callback(Output("asw-layout", "style"), Output("mcm-layout", "style"), Input("app-mode", "value"))
def switch_mode(mode):
    hide = {"display": "none"}
    return (hide, {}) if mode == "mcm" else ({}, hide)


@app.callback(Output("mcm-litto-hint", "children"), Input("mcm-seabed", "value"))
def litto_hint(seabed):
    if seabed != "litto3d":
        return ""
    files = litto3d_files()
    if files:
        return f"{len(files)} dalle(s) Litto3D trouvée(s) dans data/litto3d/ : une fenêtre est tirée au hasard."
    return ("Aucune dalle dans data/litto3d/. Télécharger une dalle « MNT 1 m » (.asc) de Litto3D sur "
            "diffusion.shom.fr (Données de référence > Lidar – Litto3D), la mettre dans data/litto3d/. "
            "En attendant, le fond est synthétique.")


MCM = {}
MINES_CKPT = Path(__file__).resolve().parent / "data" / "mines" / "runs" / "cnn" / "best.pth"


def mines_classifier():
    """CNN de chasse aux mines (ml/mines_cnn.py), chargé une fois s'il a été entraîné."""
    if "clf" not in MCM:
        MCM["clf"] = None
        if MINES_CKPT.exists():
            from ml.mines_cnn import load_classifier
            MCM["clf"] = load_classifier(MINES_CKPT)
    return MCM["clf"]


@app.callback(
    Output("mcm-body", "children"), Output("mcm-msg", "children"), Output("mcm-btn", "children"),
    Output("mcm-audio", "children"),
    Input("mcm-btn", "n_clicks"), Input("mcm-truth", "value"), Input("mcm-ia-btn", "n_clicks"),
    State("mcm-seabed", "value"), State("mcm-mines", "value"), State("mcm-rocks", "value"),
    State("mcm-alt", "value"), State("mcm-freq", "value"), State("mcm-sas", "value"),
    State("mcm-looks", "value"), State("mcm-views", "value"),
    State("mcm-sound", "value"),
    prevent_initial_call=True,
)
def do_mcm(n, truth, n_ia, seabed, n_mines, n_rocks, alt, freq, sas, looks, views, sound=None):
    from dash import ctx, no_update
    if ctx.triggered_id == "mcm-ia-btn" and "sv" not in MCM:
        return (no_update, "Lancez d'abord un levé.", "▶  LANCER LE LEVÉ", no_update)
    new_survey = ctx.triggered_id == "mcm-btn" or "sv" not in MCM
    if new_survey:
        MCM["sv"] = mines_survey(seabed, int(n_mines or 0), int(n_rocks or 0), float(alt or 15), float(freq or 100),
                                 30.0, sas == "sas", seed=int(n or 0), looks=int(looks or 1),
                                 n_views=int(views or 1))
        MCM["cnn_missing"] = False
    if ctx.triggered_id == "mcm-ia-btn" and not MCM["sv"].get("ia"):
        clf = mines_classifier()
        MCM["cnn_missing"] = clf is None
        if clf is not None:
            mines_apply_ia(MCM["sv"], clf)
    sv = MCM["sv"]
    inf = sv["img"]["info"]
    found = sum(o.get("found", False) for o in sv["objs"] if o["kind"] != "rock")
    n_m = sum(o["kind"] != "rock" for o in sv["objs"])
    nv = sv["n_views"]
    cnn = any("p" in c for c in sv["cands"])
    rows = [html.Tr([html.Th(h) for h in ("#", "distance", "vues", "hauteur (ombre)", "étendue", "reflet",
                                          "règles", *(("p(mine) IA",) if cnn else ()), "décision", "vérité")])]
    for k, c in enumerate(sv["cands"], 1):
        rows.append(html.Tr([html.Td(str(k)), html.Td(f"{c['y']:.0f} m"), html.Td(f"{c.get('n_views', 1)}/{nv}"),
                             html.Td(f"{c['height']:.2f} m"), html.Td(f"{c['length']:.1f} m"),
                             html.Td(f"{c['peak']:+.0f} dB"),
                             html.Td(c.get("label_rules", c["label"]), title=" · ".join(c["reasons"])),
                             *((html.Td(f"{c['p']:.2f}"),) if cnn else ()),
                             html.Td(html.B(c["label"]), style={"color": MINE_COLORS[c["label"]]}),
                             html.Td(c["truth"] if truth else "—")]))
    lat = "SAS" if sv["sas"] else "sonar latéral classique"
    warn = []
    if MCM.get("cnn_missing"):
        warn.append("⚠ IA pas encore entraînée (data/mines/runs/cnn/best.pth absent) : classification par règles. "
                    "Lancer ml/mines_generate.py puis ml/mines_cnn.py.")
    if sv["altitude"] > 0.15 * sv["y"][-1]:
        warn.append(f"⚠ Drone haut ({sv['altitude']:.0f} m pour {sv['y'][-1]:.0f} m de portée) : les ombres sont "
                    f"courtes (L = h·y/(H−h) ≈ {0.55 * 50 / (sv['altitude'] - 0.55):.1f} m pour une mine à 50 m). "
                    f"Règle pratique : altitude ≈ 10 % de la portée.")
    if inf["snr_far"] < 6:
        warn.append(f"⚠ Bout de fauchée dans le bruit (RSB ≈ {inf['snr_far']:.0f} dB à {sv['y'][-1]:.0f} m) : "
                    f"absorption {inf['alpha']:.0f} dB/km à {sv['f_khz']:.0f} kHz. Baisser la fréquence ou la portée.")
    g = lambda fig: dcc.Graph(figure=fig, config={"displaylogo": False})
    step = lambda num, title, text: html.Div(className="mcm-step", children=[
        html.Div(num, className="mcm-num"), html.Div([html.Div(title, className="mcm-step-title"),
                                                     html.Div(text, className="hint")])])
    n_decl = sum(c["label"] == "objet type mine" for c in sv["cands"])
    n_ok = sum(c["label"] == "objet type mine" and c["truth"].startswith("mine") for c in sv["cands"])
    who = "l'IA (CNN)" if cnn else "les règles"
    body = html.Div(children=[
        html.Div(className="mcm-flow", children=[
            html.Span("① Le décor"), html.Span("→"), html.Span(f"② {nv} passe(s) de pings"), html.Span("→"),
            html.Span("③a Détecter les ombres"), html.Span("→"), html.Span(f"③b Classer (règles{' + IA' if cnn else ''})")]),
        *[html.Div(w, className="hint pad", style={"color": "#fbbf24"}) for w in warn],

        step("①", "Le décor : je pose les objets sur le fond",
             f"{SEABEDS[seabed]}" + (f" ({sv['note']})" if sv["note"] else "") + f", {n_m} mine(s) (barres cyan : mines cylindriques "
             f"couchées, orientées comme leur axe ; triangles roses : mines tronconiques) et "
             f"{len(sv['objs']) - n_m} rocher(s) (ronds blancs). Le drone vole à {sv['altitude']:.0f} m du fond "
             f"le long de {nv} route(s) (flèches) et image le côté droit de sa route."),
        g(mines_scene_figure(sv)),

        step("②", "Les pings : le drone image le fond",
             f"{lat}, {sv['f_khz']:.0f} kHz. Chaque ping donne une ligne de l'image ; ligne après ligne, le drone "
             f"construit une bande de 100 m. Un objet renvoie un reflet clair sur sa face tournée vers le drone, "
             f"puis laisse une OMBRE noire derrière lui. Le niveau chute avec la distance (propagation). "
             f"Résolution : {inf['res_r'] * 100:.1f} cm en distance, "
             + (f"{inf['res_x_near'] * 100:.0f} cm le long de la route partout (SAS)." if sv["sas"] else
                f"{inf['res_x_near'] * 100:.0f} cm à {sv['y'][0]:.0f} m mais {inf['res_x_far']:.1f} m à "
                f"{sv['y'][-1]:.0f} m le long de la route (le faisceau s'élargit).")),
        g(mines_image_figure(sv, processed=False, title="Passe 1 : image brute (drone à gauche, hors image)")),
        *([html.Div("Les autres passes voient le même fond depuis un autre côté (chaque image dans le repère de sa "
                    "passe, drone à gauche) : les ombres partent dans une autre direction.", className="hint pad"),
           html.Div(className="row", children=[html.Div(className="grow", children=g(mines_view_figure(v, raw=True)))
                                               for v in sv["views"][1:]])] if nv > 1 else []),
        eq_box("mines_echo", "absorption", "mines_res"),

        step("③a", "Analyse de l'image : où sont les ombres ?",
             "On rend le gain perdu en propagation (TVG) et on divise par le niveau moyen du fond : 0 dB = fond, "
             "reflet > 0, ombre ≪ 0. Toute zone nettement sous le fond (< −8 dB) et assez grande devient une "
             f"détection (carré blanc numéroté). La longueur de l'ombre donne la hauteur de l'objet. "
             f"{len(sv['cands'])} détection(s)" + (f", regroupées entre les {nv} passes." if nv > 1 else ".")),
        html.Div(className="row", children=[
            html.Div(className="grow", children=[
                g(mines_image_figure(sv, processed=True, show_truth=bool(truth), neutral=True,
                                     title="Passe 1 : image traitée et détections")),
                eq_box("mines_tvg")]),
            html.Div(className="side", children=[g(mines_geometry_figure(sv["altitude"])), eq_box("mines_shadow")]),
        ]),

        step("③b", f"Classification : mine ou pas ? ({'règles puis IA' if cnn else 'règles'})",
             "Pour chaque détection, on découpe une vignette de 6,4 × 9,6 m autour du reflet et de l'ombre. "
             "Les règles d'expert regardent 4 mesures (hauteur, étendue, régularité de l'ombre, reflet). "
             + ("L'IA (CNN) regarde directement la vignette et donne une probabilité p(mine) ; avec plusieurs "
                "passes, on moyenne p. " if cnn else
                "Pour affiner, cliquer sur « 🧠 Classification IA » à gauche : un réseau entraîné sur des "
                "milliers de vignettes simulées regarde la forme du reflet et de l'ombre. ")
             + f"Résultat : {n_decl} objet(s) déclaré(s) mine par {who}"
             + (f", dont {n_ok} vraie(s) mine(s) ; {found}/{n_m} mines vues par la détection." if truth else ".")),
        g(mines_snippets_figure(sv["cands"])),
        html.Div(className="pad", children=[html.Table(className="table", children=rows) if sv["cands"] else
                                            html.Div("Aucune ombre d'objet détectée.", className="hint")]),
        eq_box("mines_rules", *(("mines_cnn",) if cnn else ())),
    ])
    audio = no_update
    if new_survey:
        audio = None
        if sound and "on" in sound:
            uri, ai = make_survey_audio(sv)
            v0 = [c for c in sv["views"][0]["cands"]] if sv.get("views") else sv["cands"]
            ts = sorted({round(ai["t_of_x"](c["x"]), 1) for c in v0 if ai["t_of_x"](c["x"]) < ai["duration"]})
            audio = html.Div([
                html.Audio(src=uri, autoPlay=True, controls=True, className="audio-player"),
                html.Div(f"{ai['duration']:.1f} s · {ai['n_ping']} pings, un tous les {ai['step']:g} m, toutes les "
                         f"{ai['pri'] * 1000:.0f} ms · ralenti ×{ai['slow']:g} (vraie cadence PRI = 2·R/c ≈ "
                         f"{(ai['pri'] - 0.02) / ai['slow'] * 1000:.0f} ms) · {sv['f_khz']:.0f} kHz transposés à "
                         f"{ai['f_audio'] / 1000:g} kHz. Écoutez le souffle du fond : un reflet d'objet fait un clic, "
                         f"son ombre un trou." + (" Objets détectés en passe 1 vers " +
                                                  ", ".join(f"{t:g}" for t in ts) + " s." if ts else ""),
                         className="hint"),
                eq_box("mines_audio")])
    return body, ((f"🧠 IA appliquée : {n_decl} objet(s) déclaré(s) mine. " if cnn else "")
                  + f"{len(sv['cands'])} objet(s) détecté(s) · {found}/{n_m} mines trouvées · {nv} passe(s), "
                  f"{sv['looks']} ping(s). Après un changement de réglage, relancez le levé."), "▶  LANCER LE LEVÉ", audio


@app.callback(Output("bw", "disabled"), Output("bw-note", "children"), Input("pulse", "value"))
def bw_for_pulse(pulse):
    """En CW la bande n'existe pas (fréquence pure) : le champ est grisé et on rappelle d'où vient la résolution."""
    if pulse == "CW":
        return True, "Sans effet en CW : la résolution vient de la durée (c·T/2)."
    return False, "Résolution c/2B ; la durée ne règle plus que l'énergie."


app.clientside_callback(
    """
    function(n) {
        if (!n) { return window.dash_clientside.no_update; }
        return '⏳  Levé en cours…';
    }
    """,
    Output("mcm-btn", "children", allow_duplicate=True), Input("mcm-btn", "n_clicks"), prevent_initial_call=True,
)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    app.run(debug=a.debug, port=a.port)
