"""Figures Plotly de l'interface (thème sombre « console sonar »)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .physics import sound_speed_mackenzie
from .ship import FRIGATE, offset
from .ship import silhouette as ship_silhouette
from .submarine import SUB, silhouette

C = dict(
    bg="#0a1020", panel="#0f1a2e", grid="rgba(148,163,184,0.10)", text="#cbd5e1",
    muted="#7c8aa5", cyan="#22d3ee", amber="#fbbf24", rose="#fb7185",
    violet="#a78bfa", lime="#a3e635", land="#1c2333", water="#0b2540",
    sediment="#3a2e22", hull="#0f172a",
)
FONT = dict(family="Inter, 'Segoe UI', system-ui, sans-serif", color=C["text"], size=12)

LAYERS = {
    "bathy": dict(label="Bathymétrie", unit="m", cmap="deep"),
    "T": dict(label="Température", unit="°C", cmap="thermal"),
    "S": dict(label="Salinité", unit="psu", cmap="haline"),
    "c": dict(label="Célérité", unit="m/s", cmap="tempo"),
    "hs": dict(label="Houle Hs", unit="m", cmap="amp"),
}


def _style(fig, height=None, margin=None):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=FONT, margin=margin or dict(l=55, r=20, t=30, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.02, x=0, yanchor="bottom"),
        hoverlabel=dict(bgcolor=C["panel"], bordercolor=C["cyan"], font=FONT),
    )
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False, linecolor="rgba(148,163,184,0.3)")
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, linecolor="rgba(148,163,184,0.3)")
    return fig


# ---------------------------------------------------------------------------
# Carte
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Symboles vus de dessus (forme + direction), communs à la carte et à la vue zoomée
# ---------------------------------------------------------------------------
SUB_COLOR, SUB_EDGE = "#050505", "#f8fafc"        # sous-marin : noir, liseré blanc
SHIP_COLOR, SHIP_EDGE = "#ef4444", "#f8fafc"      # frégate : rouge, liseré blanc
M_PER_DEG_F = 111_195.0


def _sub_plan(L):
    """Contour du sous-marin vu de dessus, avant vers +y : étrave arrondie, coque, cône arrière, barres de plongée."""
    s = np.linspace(0.5, -0.5, 60)
    w = np.where(s > 0.32, np.sqrt(np.clip(1 - ((s - 0.32) / 0.18) ** 2, 0, 1)),
                 np.where(s < -0.18, 0.18 + 0.82 * (s + 0.5) / 0.32, 1.0)) * 0.085
    x = np.concatenate([w, [0.045, 0.16, 0.16, 0.025, -0.025, -0.16, -0.16, -0.045], -w[::-1]])
    y = np.concatenate([s, [-0.40, -0.44, -0.48, -0.5, -0.5, -0.48, -0.44, -0.40], s[::-1]])
    return x * L, y * L


def _ship_plan(L):
    """Contour de la frégate vue de dessus, étrave pointue vers +y, tableau arrière droit."""
    x = np.array([0.0, 0.05, 0.075, 0.075, 0.065, -0.065, -0.075, -0.075, -0.05, 0.0])
    y = np.array([0.5, 0.32, 0.12, -0.42, -0.5, -0.5, -0.42, 0.12, 0.32, 0.5])
    return x * L, y * L


def _place(x, y, heading):
    """Tourne (x, y) en mètres selon le cap (0 = nord, sens horaire) -> (est, nord)."""
    h = np.radians(heading)
    return x * np.cos(h) + y * np.sin(h), -x * np.sin(h) + y * np.cos(h)


def _vessel_traces(kind, lat, lon, heading, L, to_xy, label=None, hover=""):
    """Traces Plotly d'un bâtiment : sillage pointillé, silhouette remplie, étiquette.

    to_xy(east_m, north_m) -> coordonnées du graphique (lon/lat pour la carte, km pour le zoom)."""
    px, py = (_sub_plan if kind == "sub" else _ship_plan)(L)
    col, edge = (SUB_COLOR, SUB_EDGE) if kind == "sub" else (SHIP_COLOR, SHIP_EDGE)
    e, n = _place(px, py, heading)
    X, Y = to_xy(e, n)
    we, wn = _place(np.array([0.0, 0.0]), np.array([-0.55 * L, -1.4 * L]), heading)   # sillage derrière
    WX, WY = to_xy(we, wn)
    out = [go.Scatter(x=WX, y=WY, mode="lines", hoverinfo="skip", showlegend=False,
                      line=dict(color=edge, width=1.2, dash="dot")),
           go.Scatter(x=X, y=Y, mode="lines", fill="toself", fillcolor=col, hoverinfo="skip", showlegend=False,
                      line=dict(color=edge, width=1.6)),
           go.Scatter(x=[float(np.mean(X))], y=[float(np.mean(Y))], mode="markers", showlegend=False,
                      marker=dict(size=14, color="rgba(0,0,0,0)"), hovertemplate=hover + "<extra></extra>")]
    return out

def map_figure(env, layer, sub, ship=None, geo=None, towed=None):
    lay = LAYERS[layer]
    depth = sub["depth"] if layer in ("T", "S", "c") else 0.0
    Z = env.layer(layer, depth)
    title_depth = f" à {env.depth[np.argmin(np.abs(env.depth - depth))]:.0f} m" if layer in ("T", "S", "c") else ""

    # Échelle de couleurs robuste (les estuaires ne doivent pas écraser la salinité)
    if layer == "bathy" or not np.isfinite(Z).any():
        zmin = zmax = None
    else:
        zmin, zmax = (float(v) for v in np.nanpercentile(Z, [1, 99]))

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=Z, x=env.lon, y=env.lat, colorscale=lay["cmap"], zmin=zmin, zmax=zmax,
        reversescale=False, customdata=env.bathy,
        colorbar=dict(title=dict(text=f"{lay['unit']}", side="right"), thickness=12, len=0.85,
                      outlinewidth=0, tickfont=dict(size=10)),
        hovertemplate=("%{y:.3f}°N  %{x:.3f}°E<br>" + lay["label"] + title_depth +
                       " : %{z:.2f} " + lay["unit"] + "<br>Fond : %{customdata:.0f} m<extra></extra>"),
        zsmooth="best",
    ))
    # Isobathes
    for lvl, w in ((100, 0.6), (200, 1.2), (1000, 0.6), (2000, 0.6), (4000, 0.6)):
        if np.nanmax(env.bathy) > lvl:
            fig.add_trace(go.Contour(
                z=env.bathy, x=env.lon, y=env.lat, showscale=False, hoverinfo="skip",
                contours=dict(coloring="none", start=lvl, end=lvl, size=1, showlabels=True,
                              labelfont=dict(size=9, color="rgba(226,232,240,0.6)")),
                line=dict(width=w, color="rgba(226,232,240,0.45)"),
            ))
    # Frégate : cercles de distance, ligne de visée, symbole
    if ship is not None:
        t = np.linspace(0, 360, 121)
        for rk in (5, 10, 20, 40):
            pts = [offset(ship["lat"], ship["lon"], rk * 1000, b) for b in t]
            fig.add_trace(go.Scatter(
                x=[p[1] for p in pts], y=[p[0] for p in pts], mode="lines", hoverinfo="skip",
                line=dict(color="rgba(226,232,240,0.35)", width=1, dash="dot")))
            la, lo = offset(ship["lat"], ship["lon"], rk * 1000, 45)
            fig.add_trace(go.Scatter(x=[lo], y=[la], mode="text", text=[f"{rk} km"], hoverinfo="skip",
                                     textfont=dict(size=9, color="rgba(226,232,240,0.75)")))
        fig.add_trace(go.Scatter(
            x=[ship["lon"], sub["lon"]], y=[ship["lat"], sub["lat"]], mode="lines", hoverinfo="skip",
            line=dict(color="rgba(251,191,36,0.8)", width=1.5, dash="dash")))
        if geo is not None:
            fig.add_trace(go.Scatter(
                x=[0.5 * (ship["lon"] + sub["lon"])], y=[0.5 * (ship["lat"] + sub["lat"])],
                mode="text", text=[f"{geo['dist'] / 1000:.1f} km"], textposition="top center",
                hoverinfo="skip", textfont=dict(size=12, color=C["amber"])))
        if towed is not None:  # corps remorqué dans le sillage
            fig.add_trace(go.Scatter(
                x=[ship["lon"], towed["lon"]], y=[ship["lat"], towed["lat"]], mode="lines+markers",
                line=dict(color=C["amber"], width=1.5, dash="dot"),
                marker=dict(size=[0, 9], color=C["amber"], symbol="circle", line=dict(color="#020617", width=1)),
                hovertemplate=f"Sonar remorqué · {towed['depth']:.0f} m<extra></extra>"))

    # Symboles agrandis (forme et direction visibles) : ~6 % de la largeur de la carte ; pointillés = sillage
    lat0 = float(np.mean(env.lat))
    L_sym = 0.06 * (env.lon[-1] - env.lon[0]) * M_PER_DEG_F * np.cos(np.radians(lat0))

    def to_ll(ref):
        return lambda e, n: (ref["lon"] + e / (M_PER_DEG_F * np.cos(np.radians(ref["lat"]))),
                             ref["lat"] + n / M_PER_DEG_F)
    if ship is not None:
        for t in _vessel_traces("ship", ship["lat"], ship["lon"], ship["heading"], L_sym, to_ll(ship),
                                hover=f"Frégate · cap {ship['heading']:.0f}°<br>Sonar de coque à "
                                      f"{FRIGATE.immersion_sonar:.0f} m"):
            fig.add_trace(t)
        fig.add_annotation(x=ship["lon"], y=ship["lat"], text="Frégate", showarrow=False, xshift=-38, yshift=14,
                           font=dict(color="#fecaca", size=11), bgcolor="rgba(2,6,23,0.65)", borderpad=2)
    for t in _vessel_traces("sub", sub["lat"], sub["lon"], sub["heading"], L_sym, to_ll(sub),
                            hover=f"Sous-marin<br>Immersion {sub['depth']:.0f} m · cap {sub['heading']:.0f}°"):
        fig.add_trace(t)
    fig.add_annotation(x=sub["lon"], y=sub["lat"], text=f"Sous-marin · {sub['depth']:.0f} m", showarrow=False,
                       xshift=58, yshift=-14, font=dict(color="#f8fafc", size=11), bgcolor="rgba(2,6,23,0.65)",
                       borderpad=2)
    lat_m = float(np.mean(env.lat))
    fig.update_layout(
        showlegend=False, dragmode="pan", clickmode="event",
        title=dict(text=f"{lay['label']}{title_depth}", x=0.01, y=0.985, font=dict(size=13)),
        plot_bgcolor=C["land"],
    )
    fig.update_xaxes(title="Longitude (°)", range=[env.lon[0], env.lon[-1]], constrain="domain")
    fig.update_layout(uirevision=env.name)  # garde le zoom tant que l environnement ne change pas
    fig.update_yaxes(title="Latitude (°)", range=[env.lat[0], env.lat[-1]],
                     scaleanchor="x", scaleratio=1 / np.cos(np.radians(lat_m)), constrain="domain")
    _style(fig, height=520, margin=dict(l=55, r=10, t=36, b=45))
    fig.update_layout(plot_bgcolor=C["land"])
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# Vue de côté à l'échelle
# ---------------------------------------------------------------------------
def side_view_figure(env, sub, info):
    zs = sub["depth"]
    zb_local = info["fond"]
    hs, tp = info["hs"], info["tp"]
    half_w = 160.0

    # Bathymétrie le long du cap (devant / derrière)
    r1, z1, *_ = env.section(sub["lat"], sub["lon"], sub["heading"], half_w + 50, n=60)
    r2, z2, *_ = env.section(sub["lat"], sub["lon"], sub["heading"] + 180, half_w + 50, n=60)
    xb = np.concatenate([-r2[::-1], r1[1:]])
    zb = np.concatenate([z2[::-1], z1[1:]])

    # Fenêtre verticale : toute la colonne si peu profond, sinon zoom autour du sous-marin
    if zb_local <= 260:
        ztop, zbot = -max(12, hs * 1.5), zb_local + 15
    else:
        ztop = max(-max(12, hs * 1.5), zs - 120)
        zbot = min(zb_local + 15, zs + 120)
        if zbot - ztop < 240:
            ztop = zbot - 240

    fig = go.Figure()
    # Eau
    fig.add_shape(type="rect", x0=-half_w, x1=half_w, y0=max(ztop, 0), y1=zbot,
                  fillcolor=C["water"], line_width=0, layer="below")
    # Surface avec houle (onde de période Tp, eau profonde)
    if ztop < 5:
        lam = 9.81 * tp**2 / (2 * np.pi)
        xw = np.linspace(-half_w, half_w, 400)
        eta = (hs / 2) * np.sin(2 * np.pi * xw / lam)
        fig.add_trace(go.Scatter(
            x=np.concatenate([xw, [half_w, -half_w]]), y=np.concatenate([-eta, [0.0, 0.0]]),
            fill="toself", fillcolor=C["water"], line=dict(width=0), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xw, y=-eta, mode="lines", hoverinfo="skip",
                                 line=dict(color="#7dd3fc", width=2)))
        fig.add_annotation(x=-half_w + 4, y=ztop + 2, xanchor="left", yanchor="top", showarrow=False,
                           text=f"Hs {hs:.1f} m · Tp {tp:.1f} s · λ {lam:.0f} m",
                           font=dict(size=11, color="#7dd3fc"))
    # Fond
    if zbot > zb.min():
        fig.add_trace(go.Scatter(
            x=np.concatenate([xb, [xb[-1], xb[0]]]), y=np.concatenate([zb, [zbot + 50, zbot + 50]]),
            fill="toself", fillcolor=C["sediment"], line=dict(color="#a8835a", width=1.5),
            hoverinfo="skip"))

    # Sous-marin (avant vers la droite = sens du cap)
    sil = silhouette(0.0, zs, cap_sens=1)
    for key, col in (("rudder", "#334155"), ("rudder_low", "#334155"), ("hull", C["hull"]), ("sail", C["hull"])):
        x, z = sil[key]
        fig.add_trace(go.Scatter(x=x, y=z, fill="toself", fillcolor=col, mode="lines",
                                 line=dict(color=C["cyan"], width=1.4), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0], y=[zs], mode="markers", marker=dict(size=1, opacity=0),
                             hovertemplate=f"Axe à {zs:.0f} m<extra></extra>"))

    # Cotes
    L = SUB.longueur
    yk = zs + SUB.diametre / 2 + 9
    fig.add_annotation(x=-L / 2, y=yk, ax=L / 2, ay=yk, xref="x", yref="y", axref="x", ayref="y",
                       arrowhead=3, arrowside="end+start", arrowcolor=C["muted"], text="")
    fig.add_annotation(x=0, y=yk + 2, text=f"{L:.0f} m", showarrow=False, yanchor="top",
                       font=dict(size=11, color=C["muted"]))
    fig.add_annotation(x=L / 2 + 6, y=zs, text=f"▶ cap {sub['heading']:.0f}°", showarrow=False,
                       xanchor="left", font=dict(size=11, color=C["cyan"]))
    if zbot >= zb_local:
        xq = -L / 2 - 15
        fig.add_annotation(x=xq, y=zs + SUB.diametre / 2, ax=xq, ay=zb_local, xref="x", yref="y",
                           axref="x", ayref="y", arrowhead=3, arrowside="end+start",
                           arrowcolor=C["amber"], text="")
        fig.add_annotation(x=xq - 3, y=(zs + zb_local) / 2, xanchor="right", showarrow=False,
                           text=f"{info['sous_quille']:.0f} m<br>sous quille",
                           font=dict(size=11, color=C["amber"]))
    if ztop <= 0:
        xs_ = L / 2 + 20
        top = zs - SUB.diametre / 2 - SUB.kiosque_haut
        fig.add_annotation(x=xs_, y=0, ax=xs_, ay=top, xref="x", yref="y", axref="x", ayref="y",
                           arrowhead=3, arrowside="end+start", arrowcolor="#7dd3fc", text="")
        fig.add_annotation(x=xs_ + 3, y=top / 2, xanchor="left", showarrow=False,
                           text=f"{max(top, 0):.0f} m<br>sur kiosque", font=dict(size=11, color="#7dd3fc"))

    fig.update_layout(showlegend=False, title=dict(text="Vue de côté à l'échelle", x=0.01, font=dict(size=13)))
    fig.update_xaxes(range=[-half_w, half_w], title="Distance le long du cap (m)")
    fig.update_yaxes(range=[zbot, ztop], title="Profondeur (m)", scaleanchor="x", scaleratio=1,
                     constrain="domain")
    _style(fig, height=430, margin=dict(l=55, r=15, t=36, b=45))
    return fig


# ---------------------------------------------------------------------------
# Profils T / S / c au point du sous-marin
# ---------------------------------------------------------------------------
def profile_figure(env, sub, info, ship=None):
    z, T, S = env.profile_at(sub["lat"], sub["lon"])
    fond = info["fond"]
    m = z <= fond + 1e-6
    z, T, S = z[m], T[m], S[m]
    if z[-1] < fond:  # prolonge jusqu'au fond
        z = np.append(z, fond); T = np.append(T, T[-1]); S = np.append(S, S[-1])
    c = sound_speed_mackenzie(T, S, z)

    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Température (°C)", "Salinité (psu)", "Célérité (m/s)"))
    for col, (x, color, fmt) in enumerate(((T, C["rose"], ".2f"), (S, C["violet"], ".2f"),
                                           (c, C["cyan"], ".1f")), start=1):
        fig.add_trace(go.Scatter(x=x, y=z, mode="lines", line=dict(color=color, width=2.2),
                                 hovertemplate="%{y:.0f} m : %{x:" + fmt + "}<extra></extra>"),
                      row=1, col=col)
        xv = np.interp(sub["depth"], z, x)
        fig.add_trace(go.Scatter(x=[xv], y=[sub["depth"]], mode="markers",
                                 marker=dict(symbol="diamond", size=11, color=color,
                                             line=dict(color="white", width=1)),
                                 hovertemplate="Sous-marin : %{x:" + fmt + "}<extra></extra>"),
                      row=1, col=col)
        # Bande du sous-marin
        fig.add_hrect(y0=sub["depth"] - SUB.diametre / 2, y1=sub["depth"] + SUB.diametre / 2,
                      fillcolor="rgba(34,211,238,0.18)", line_width=0, row=1, col=col)
        # Profondeur de couche
        if info["sld"] > 0:
            fig.add_hline(y=info["sld"], line=dict(color=C["amber"], dash="dot", width=1), row=1, col=col)
    if info["sld"] > 0:
        fig.add_annotation(x=1, xref="x3 domain", y=info["sld"], yref="y", xanchor="right", yanchor="bottom",
                           text=f"couche {info['sld']:.0f} m", showarrow=False,
                           font=dict(size=10, color=C["amber"]))
    if ship is not None:
        zf, Tf, Sf = env.profile_at(ship["lat"], ship["lon"])
        ff = env.bathy_at(ship["lat"], ship["lon"])
        mf = zf <= min(ff, fond) + 1e-6
        cf = sound_speed_mackenzie(Tf, Sf, zf)
        for col, x in enumerate((Tf, Sf, cf), start=1):
            fig.add_trace(go.Scatter(x=x[mf], y=zf[mf], mode="lines", name="frégate",
                                     line=dict(color=C["amber"], width=1.6, dash="dash"),
                                     hovertemplate="Frégate %{y:.0f} m : %{x:.2f}<extra></extra>"),
                          row=1, col=col)
        fig.add_annotation(x=1, xref="paper", y=1.075, yref="paper", yanchor="bottom", xanchor="right",
                           showarrow=False, text="— sous-marin   - - frégate",
                           font=dict(size=10, color=C["muted"]))
    fig.update_yaxes(title_text="Profondeur (m)", row=1, col=1)
    fig.update_yaxes(range=[fond * 1.02, 0])
    fig.update_layout(showlegend=False)
    for a in fig.layout.annotations[:3]:
        a.font = dict(size=12, color=C["text"])
    _style(fig, height=430, margin=dict(l=60, r=15, t=40, b=40))
    return fig


# ---------------------------------------------------------------------------
# Frégate à l'échelle
# ---------------------------------------------------------------------------
def ship_view_figure(env, ship, info, towed=None):
    """Frégate à l'échelle. towed = dict(depth, tow) : ajoute le câble et le poisson du sonar remorqué."""
    hs, tp, fond = info["hs"], info["tp"], info["fond"]
    L = FRIGATE.longueur
    half_w = 115.0
    ztop = -FRIGATE.franc_bord - 30.0
    zbot = min(fond + 5, 60.0)
    x_min, x_max = -half_w, half_w
    if towed is not None:
        z_f = min(float(towed["depth"]), fond - 5)
        x_f = -L / 2 - float(towed["tow"])
        x_min, x_max = x_f - 50, L / 2 + 40
        zbot = min(fond + 5, max(60.0, z_f + 45))

    fig = go.Figure()
    fig.add_shape(type="rect", x0=x_min, x1=x_max, y0=0, y1=zbot, fillcolor=C["water"],
                  line_width=0, layer="below")
    lam = 9.81 * tp**2 / (2 * np.pi)
    xw = np.linspace(x_min, x_max, 600)
    eta = (hs / 2) * np.sin(2 * np.pi * xw / lam)
    fig.add_trace(go.Scatter(x=np.concatenate([xw, [x_max, x_min]]),
                             y=np.concatenate([-eta, [0.0, 0.0]]), fill="toself",
                             fillcolor=C["water"], line=dict(width=0), hoverinfo="skip"))
    if fond <= zbot:
        fig.add_shape(type="rect", x0=x_min, x1=x_max, y0=fond, y1=zbot + 20,
                      fillcolor=C["sediment"], line=dict(color="#a8835a", width=1.5))

    sil = ship_silhouette(0.0, cap_sens=1)
    for key, fill in (("superstructure", "#1f2937"), ("mast", "#1f2937"), ("hull", "#111827"),
                      ("dome", "#111827")):
        x, z = sil[key]
        fig.add_trace(go.Scatter(x=x, y=z, fill="toself", fillcolor=fill, mode="lines",
                                 line=dict(color=C["amber"], width=1.3), hoverinfo="skip"))
    # Surface par-dessus la coque (ligne de flottaison)
    fig.add_trace(go.Scatter(x=xw, y=-eta, mode="lines", hoverinfo="skip",
                             line=dict(color="#7dd3fc", width=2)))
    xs, zs = sil["sonar"]
    fig.add_trace(go.Scatter(x=[xs], y=[zs], mode="markers",
                             marker=dict(size=10, color=C["amber"], symbol="circle",
                                         line=dict(color="white", width=1)),
                             hovertemplate=f"Antenne sonar · {zs:.0f} m<extra></extra>"))
    # Arcs d'émission (sonar actif seulement)
    if towed is None:
        for rad in (8, 14, 20):
            th = np.linspace(-0.45 * np.pi, 0.45 * np.pi, 40)
            fig.add_trace(go.Scatter(x=xs + rad * np.cos(th), y=zs + rad * np.sin(th), mode="lines",
                                     hoverinfo="skip", line=dict(color="rgba(251,191,36,0.5)", width=1.2)))
    else:
        # câble : du tableau arrière au poisson, avec une courbure (traînée de l'eau)
        t = np.linspace(0, 1, 60)
        x0c, z0c = -L / 2 + 2, 2.0
        xc = x0c + (x_f - x0c) * t
        zc = z0c + (z_f - z0c) * t ** 1.7
        fig.add_trace(go.Scatter(x=xc, y=zc, mode="lines", hoverinfo="skip",
                                 line=dict(color=C["amber"], width=1.6, dash="dot")))
        # poisson remorqué (corps profilé, agrandi ×2 pour rester visible) + ailerons
        lf = 12.0
        tt = np.linspace(0, 2 * np.pi, 60)
        fig.add_trace(go.Scatter(x=x_f + lf / 2 * np.cos(tt), y=z_f + 2.0 * np.sin(tt), fill="toself",
                                 fillcolor="#111827", mode="lines", line=dict(color=C["amber"], width=1.5),
                                 hovertemplate=f"Sonar remorqué · {z_f:.0f} m · câble {towed['tow']:.0f} m"
                                               "<extra></extra>"))
        fig.add_trace(go.Scatter(x=[x_f - lf / 2, x_f - lf / 2 - 3, x_f - lf / 2 - 3, x_f - lf / 2],
                                 y=[z_f, z_f - 3.5, z_f + 3.5, z_f], fill="toself", fillcolor="#111827",
                                 mode="lines", line=dict(color=C["amber"], width=1.2), hoverinfo="skip"))
        for rad in (10, 18, 26):          # émission omnidirectionnelle en gisement, ici vers l'avant et l'arrière
            for a0 in (0.0, np.pi):
                th = np.linspace(a0 - 0.4 * np.pi, a0 + 0.4 * np.pi, 40)
                fig.add_trace(go.Scatter(x=x_f + rad * np.cos(th), y=z_f + rad * np.sin(th), mode="lines",
                                         hoverinfo="skip", line=dict(color="rgba(251,191,36,0.5)", width=1.2)))
        fig.add_annotation(x=x_f, y=z_f + 8, yanchor="top", showarrow=False,
                           text=f"sonar remorqué (VDS)<br>{z_f:.0f} m · {towed['tow']:.0f} m derrière",
                           font=dict(size=11, color=C["amber"]))
        fig.add_annotation(x=(x0c + x_f) / 2, y=z0c + (z_f - z0c) * 0.5 ** 1.7, xanchor="left", yanchor="bottom",
                           showarrow=False, text="câble", font=dict(size=10, color=C["amber"]))
    yk = ztop + 4
    fig.add_annotation(x=-L / 2, y=yk, ax=L / 2, ay=yk, xref="x", yref="y", axref="x", ayref="y",
                       arrowhead=3, arrowside="end+start", arrowcolor=C["muted"], text="")
    fig.add_annotation(x=0, y=yk - 1, text=f"{L:.0f} m", showarrow=False, yanchor="bottom",
                       font=dict(size=11, color=C["muted"]))
    fig.add_annotation(x=xs + 22, y=zs + 2, xanchor="left", showarrow=False,
                       text=f"sonar de coque<br>{zs:.0f} m" + (" (non utilisé)" if towed is not None else ""),
                       font=dict(size=11, color=C["amber"] if towed is None else C["muted"]))
    fig.add_annotation(x=x_min + 4, y=zbot - 2, xanchor="left", yanchor="bottom", showarrow=False,
                       text=f"Hs {hs:.1f} m · Tp {tp:.1f} s · fond {fond:.0f} m",
                       font=dict(size=11, color="#7dd3fc"))
    title = "Frégate à l'échelle" if towed is None else "Frégate et sonar remorqué, à l'échelle"
    fig.update_layout(showlegend=False, title=dict(text=title, x=0.01, font=dict(size=13)))
    fig.update_xaxes(range=[x_min, x_max], title="Distance le long du cap (m)")
    fig.update_yaxes(range=[zbot, ztop], title="Profondeur (m)", scaleanchor="x", scaleratio=1,
                     constrain="domain")
    _style(fig, height=430, margin=dict(l=55, r=15, t=36, b=45))
    return fig


# ---------------------------------------------------------------------------
# Silhouettes de profil dans les coupes (distance en km, profondeur en m) : agrandies
# ---------------------------------------------------------------------------
def _profile_traces(kind, xc_km, z_axis, heading, bearing, x_span_km, z_span_m, px_per_m=0.8,
                    plot_px=(1100, 380), hover=""):
    """Sous-marin (noir) ou frégate (rouge) vus de côté dans la coupe.

    La silhouette est agrandie (px_per_m pixels par mètre réel) et raccourcie selon l'angle
    entre son cap et la coupe : dans l'axe = pleine longueur, par le travers = vue de face."""
    rel = np.radians(heading - bearing)
    sens = 1 if np.cos(rel) >= 0 else -1
    f = max(abs(np.cos(rel)), 0.12)
    sx = px_per_m * x_span_km / plot_px[0]          # km affichés par mètre réel
    sz = px_per_m * z_span_m / plot_px[1]           # m affichés par mètre réel
    if kind == "sub":
        sz *= 2.5                                   # coque fine : grossie verticalement pour rester visible
        sx *= 1.3
    out = []
    if kind == "sub":
        sil = silhouette(0.0, 0.0, cap_sens=sens)
        parts = (("rudder", SUB_COLOR), ("rudder_low", SUB_COLOR), ("sail", SUB_COLOR), ("hull", SUB_COLOR))
        edge = SUB_EDGE
    else:
        sil = ship_silhouette(0.0, cap_sens=sens)
        parts = (("superstructure", "#b91c1c"), ("mast", "#b91c1c"), ("hull", SHIP_COLOR), ("dome", SHIP_COLOR))
        edge = SHIP_EDGE
    for key, fill in parts:
        if key not in sil:
            continue
        x, z = sil[key]
        out.append(go.Scatter(x=xc_km + np.asarray(x) * f * sx, y=z_axis + np.asarray(z) * sz, mode="lines",
                              fill="toself", fillcolor=fill, line=dict(color=edge, width=1.2),
                              hoverinfo="skip", showlegend=False))
    out.append(go.Scatter(x=[xc_km], y=[z_axis], mode="markers", showlegend=False,
                          marker=dict(size=16, color="rgba(0,0,0,0)"), hovertemplate=hover + "<extra></extra>"))
    return out, f


# ---------------------------------------------------------------------------
# Coupe verticale frégate -> sous-marin
# ---------------------------------------------------------------------------
def section_figure(env, ship, sub, geo, info_ship):
    dist = geo["dist"]
    rmax = max(dist * 1.3, dist + 2000.0)
    r, zb, *_ = env.section(ship["lat"], ship["lon"], geo["bearing"], rmax, n=500)
    zmax = float(max(zb.max(), sub["depth"] + 50)) * 1.05

    # Célérité au point de la frégate en fond de coupe (profil supposé indépendant de la distance)
    z, T, S = env.profile_at(ship["lat"], ship["lon"])
    zs_ = env.profile_at(sub["lat"], sub["lon"])
    zz = np.linspace(0, zmax, 300)
    c_ship = np.interp(zz, z, sound_speed_mackenzie(T, S, z))
    c_sub = np.interp(zz, zs_[0], sound_speed_mackenzie(zs_[1], zs_[2], zs_[0]))
    rk = r / 1000

    fig = go.Figure()
    # fond de célérité interpolé entre les deux extrémités
    w = np.clip(r / max(dist, 1.0), 0, 1)
    Cgrid = c_ship[:, None] * (1 - w[None, :]) + c_sub[:, None] * w[None, :]
    fig.add_trace(go.Heatmap(
        x=rk, y=zz, z=Cgrid, colorscale="tempo", zsmooth="best",
        colorbar=dict(title=dict(text="c (m/s)", side="right"), thickness=10, len=0.8, outlinewidth=0),
        hovertemplate="%{x:.2f} km · %{y:.0f} m<br>c ≈ %{z:.1f} m/s<extra></extra>"))
    # Fond
    fig.add_trace(go.Scatter(
        x=np.concatenate([rk, [rk[-1], rk[0]]]), y=np.concatenate([zb, [zmax * 1.2, zmax * 1.2]]),
        fill="toself", fillcolor=C["sediment"], line=dict(color="#a8835a", width=1.5),
        hovertemplate="%{x:.2f} km · fond %{y:.0f} m<extra></extra>"))
    # Couche / thermocline à la frégate
    if info_ship.get("sld", 0) > 0:
        fig.add_hline(y=info_ship["sld"], line=dict(color=C["amber"], dash="dot", width=1),
                      annotation_text=f"couche {info_ship['sld']:.0f} m", annotation_position="top right",
                      annotation_font=dict(size=10, color=C["amber"]))
    elif info_ship.get("thermo", 0) > 0:
        fig.add_hline(y=info_ship["thermo"], line=dict(color=C["amber"], dash="dot", width=1),
                      annotation_text=f"thermocline {info_ship['thermo']:.0f} m",
                      annotation_position="top right", annotation_font=dict(size=10, color=C["amber"]))
    # Frégate, sonar et sous-marin (silhouettes agrandies, orientées selon leur cap)
    xspan, zspan = rk[-1], zmax
    tr, _ = _profile_traces("ship", 0.0, 0.0, ship["heading"], geo["bearing"], xspan, zspan,
                            plot_px=(1100, 300), hover=f"Frégate · cap {ship['heading']:.0f}°")
    for t_ in tr:
        fig.add_trace(t_)
    fig.add_trace(go.Scatter(
        x=[0], y=[FRIGATE.immersion_sonar], mode="markers",
        marker=dict(size=9, color=C["amber"], line=dict(color="white", width=1)),
        hovertemplate=f"Sonar de coque · {FRIGATE.immersion_sonar:.0f} m<extra></extra>"))
    tr, f_sub = _profile_traces("sub", dist / 1000, sub["depth"], sub["heading"], geo["bearing"], xspan, zspan,
                                plot_px=(1100, 300),
                                hover=f"Sous-marin · {dist / 1000:.2f} km · {sub['depth']:.0f} m")
    for t_ in tr:
        fig.add_trace(t_)
    fig.add_annotation(x=dist / 1000, y=sub["depth"], yshift=22, showarrow=False,
                       text=f"Sous-marin {sub['depth']:.0f} m" + (" · vu de face" if f_sub < 0.3 else ""),
                       font=dict(color="white", size=12), bgcolor="rgba(2,6,23,0.6)", borderpad=2)
    fig.add_annotation(x=0, y=0, yshift=30, xanchor="left", showarrow=False, text="Frégate",
                       font=dict(color="#fecaca", size=12), bgcolor="rgba(2,6,23,0.6)", borderpad=2)
    fig.update_layout(
        showlegend=False,
        title=dict(text=f"Coupe frégate → sous-marin · relèvement {geo['bearing']:.0f}° · "
                        f"{dist / 1000:.2f} km", x=0.01, font=dict(size=13)))
    fig.update_xaxes(range=[0, rk[-1]], title="Distance depuis la frégate (km)")   # frégate coupée à 0
    fig.update_yaxes(range=[zmax, -0.08 * zmax], title="Profondeur (m)")
    _style(fig, height=380, margin=dict(l=60, r=15, t=36, b=45))
    return fig


# ---------------------------------------------------------------------------
# Résultats du ping
# ---------------------------------------------------------------------------
EIGEN_COLORS = ["#22d3ee", "#a78bfa", "#f472b6", "#a3e635", "#fb923c", "#60a5fa", "#facc15", "#34d399"]


def _path_label(g):
    parts = []
    if g["ns"] == 0 and g["nb"] == 0:
        return "direct"
    if g["ns"]:
        parts.append(f"{g['ns']} surf.")
    if g["nb"]:
        parts.append(f"{g['nb']} fond")
    return " + ".join(parts)


TL_SCALE = [[0.0, "#f8fafc"], [0.12, "#cffafe"], [0.30, "#67e8f9"], [0.50, "#0891b2"],
            [0.72, "#164e63"], [0.88, "#0b2340"], [1.0, "#050b16"]]
PATH_COLORS = ["#fbbf24", "#f472b6", "#a3e635", "#fb923c", "#c4b5fd", "#fde68a"]


def _add_shadow(fig, res, row=None, col=None):
    """Zone d'ombre : grisé + contour pointillé (aucun trajet sans rebond sur le fond)."""
    sh = res["grid"].get("shadow")
    if sh is None or not sh.any():
        return
    g = res["grid"]
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Heatmap(
        x=g["r"] / 1000, y=g["z"], z=np.where(sh, 1.0, np.nan), showscale=False, zsmooth=False,
        colorscale=[[0, "rgba(71,85,105,0.62)"], [1, "rgba(71,85,105,0.62)"]], hoverongaps=False,
        hovertemplate="%{x:.2f} km · %{y:.0f} m<br><b>zone d'ombre</b> : aucun trajet direct<extra></extra>"),
        **kw)
    fig.add_trace(go.Contour(
        x=g["r"] / 1000, y=g["z"], z=sh.astype(float), showscale=False, hoverinfo="skip",
        contours=dict(start=0.5, end=0.5, size=1, coloring="none"),
        line=dict(color="#fbbf24", width=1.6, dash="dash"), showlegend=False), **kw)


def ping_section_figure(res, sub, view="tl", zoom="full", show_shadow=True):
    """Coupe frégate -> sous-marin : pertes TL en bandes de 5 dB, trajets vers le sous-marin."""
    g = res["grid"]
    rk = g["r"] / 1000
    r_b, z_b = res["section"]["r"], res["section"]["zb"]
    zmax = float(g["z"][-1])
    dist = res["geo"]["dist"]
    tl_t = res["budget"]["TL"]
    if zoom == "zoom":
        z_view = float(min(zmax, max(3 * sub["depth"], sub["depth"] + 150, 200)))
    else:
        z_view = zmax

    fig = go.Figure()
    if view == "tl":
        hi = float(np.clip(5 * np.ceil((tl_t + 20) / 5), 100, 180))
        fig.add_trace(go.Contour(
            x=rk, y=g["z"], z=g["tl"], colorscale=TL_SCALE, zmin=40, zmax=hi,
            contours=dict(start=40, end=hi, size=5, coloring="heatmap", showlabels=True,
                          labelfont=dict(size=9, color="rgba(226,232,240,0.85)")),
            line=dict(width=0.6, color="rgba(148,163,184,0.55)"), connectgaps=False, hoverongaps=False,
            colorbar=dict(title=dict(text="TL (dB)", side="right"), thickness=10, len=0.85,
                          outlinewidth=0, dtick=10),
            hovertemplate="%{x:.2f} km · %{y:.0f} m<br>TL = %{z:.1f} dB<extra></extra>"))
    else:
        fig.add_shape(type="rect", x0=0, x1=rk[-1], y0=0, y1=zmax, fillcolor=C["water"], line_width=0,
                      layer="below")
        xs, ys = [], []
        for r, z, th, b in res["rays"]:
            xs += list(r / 1000) + [None]
            ys += list(z) + [None]
        fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                                   line=dict(color="rgba(125,211,252,0.35)", width=0.7)))
    if show_shadow:
        _add_shadow(fig, res)
        sh = res["grid"].get("shadow")
        if sh is not None and sh.any():
            # étiquette au centre de gravité de la plus grande partie lointaine de l'ombre
            jj = np.nonzero(sh.any(axis=0))[0]
            j = int(jj[int(0.75 * (len(jj) - 1))])
            ii = np.nonzero(sh[:, j])[0]
            fig.add_annotation(x=g["r"][j] / 1000, y=g["z"][ii[len(ii) // 2]], showarrow=False,
                               text="<b>zone d'ombre</b>", font=dict(size=12, color="#fde68a"),
                               bgcolor="rgba(2,6,23,0.45)")
    # Fond
    fig.add_trace(go.Scatter(
        x=np.concatenate([r_b / 1000, [r_b[-1] / 1000, 0]]), y=np.concatenate([z_b, [zmax * 1.3, zmax * 1.3]]),
        fill="toself", fillcolor=C["sediment"], line=dict(color="#a8835a", width=1.5), hoverinfo="skip",
        showlegend=False))
    # Trajets vers le sous-marin : liseré sombre + couleur vive
    for i, ge in enumerate(res["eigen"][:6]):
        pr, pz = ge["path"]
        col = PATH_COLORS[i % len(PATH_COLORS)]
        fig.add_trace(go.Scatter(x=pr / 1000, y=pz, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="rgba(2,6,23,0.85)", width=5)))
        fig.add_trace(go.Scatter(
            x=pr / 1000, y=pz, mode="lines", line=dict(color=col, width=2.4),
            name=f"{_path_label(ge)} · TL {-10 * np.log10(ge['I']):.0f} dB",
            hovertemplate=f"{_path_label(ge)}<br>départ {ge['theta0']:+.1f}°<br>"
                          f"TL {-10 * np.log10(ge['I']):.1f} dB · {ge['tau']:.3f} s<extra></extra>"))
    # Sonar (coque ou remorqué) et sous-marin
    z_src = res["params"].get("z_src", FRIGATE.immersion_sonar)
    towed = res["params"].get("sonar") == "remorque"
    st_ship = res.get("stamp", {}).get("ship", {})
    bearing = res["geo"]["bearing"]
    ship_hd = float(st_ship.get("heading", bearing))
    tow = float(res["params"].get("tow", 0.0) or 0.0)
    # la coupe part de l'émetteur : la frégate est à `tow` m devant le poisson, projetée sur la coupe
    x_ship = tow * np.cos(np.radians(ship_hd - bearing)) / 1000 if towed else 0.0
    xspan, zspan = rk[-1], z_view
    tr, _ = _profile_traces("ship", x_ship, 0.0, ship_hd, bearing, xspan, zspan,
                            hover=f"Frégate · cap {ship_hd:.0f}°")
    for t_ in tr:
        fig.add_trace(t_)
    if towed:
        t = np.linspace(0, 1, 40)
        fig.add_trace(go.Scatter(x=x_ship + (0 - x_ship) * t, y=2 + (z_src - 2) * t ** 1.7, mode="lines",
                                 hoverinfo="skip", showlegend=False,
                                 line=dict(color=C["amber"], width=1.5, dash="dot")))
    # émetteur : bien visible, jamais rogné par le bord du graphique
    fig.add_trace(go.Scatter(
        x=[0], y=[z_src], mode="markers", showlegend=False, cliponaxis=False,
        marker=dict(symbol="circle", size=18 if towed else 13, color=C["amber"], line=dict(color="white", width=2.5)),
        hovertemplate=(f"Sonar remorqué · {z_src:.0f} m · câble {tow:.0f} m" if towed else "Sonar de coque")
                      + "<extra></extra>"))
    fig.add_annotation(x=0, y=z_src, xanchor="left", xshift=14, yshift=-16, showarrow=False,
                       text=(f"<b>sonar remorqué</b> · {z_src:.0f} m" if towed else "<b>sonar de coque</b>"),
                       font=dict(color=C["amber"], size=12), bgcolor="rgba(2,6,23,0.75)", borderpad=3)
    tr, f_sub = _profile_traces("sub", dist / 1000, sub["depth"], sub.get("heading", bearing), bearing, xspan, zspan,
                                hover=f"Sous-marin · TL {tl_t:.1f} dB")
    for t_ in tr:
        fig.add_trace(t_)
    fig.add_annotation(x=dist / 1000, y=sub["depth"], yshift=24, showarrow=False,
                       text=f"sous-marin · TL {tl_t:.0f} dB" + (" · vu de face" if f_sub < 0.3 else ""),
                       font=dict(color="white", size=12), bgcolor="rgba(2,6,23,0.6)", borderpad=2)
    fig.update_layout(
        title=dict(text=f"Propagation · {res['params']['f0'] / 1000:.1f} kHz · "
                        f"TL au sous-marin {tl_t:.1f} dB", x=0.01, font=dict(size=13)),
        legend=dict(orientation="h", y=-0.2, x=0, yanchor="top", font=dict(size=11)))
    fig.update_xaxes(range=[0, rk[-1]], title="Distance depuis la frégate (km)", showgrid=False)  # frégate coupée à 0
    fig.update_yaxes(range=[z_view, -0.08 * z_view], title="Profondeur (m)", showgrid=False)
    _style(fig, height=460, margin=dict(l=60, r=15, t=36, b=40))
    fig.update_layout(legend=dict(orientation="h", y=-0.2, x=0, yanchor="top"))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def ping_signal_figure(res):
    """Signal reçu (niveau), zoom sur l'écho, sortie du filtre adapté."""
    s = res["series"]
    c_m = 1500.0
    fig = make_subplots(
        rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], vertical_spacing=0.17,
        horizontal_spacing=0.08,
        subplot_titles=("Niveau reçu en fonction du temps (A-scan)",
                        "Zoom sur l'écho · signal brut", "Zoom · sortie du filtre adapté"))
    fig.add_trace(go.Scattergl(x=s["t"], y=s["lx"], mode="lines", line=dict(color=C["muted"], width=1),
                               name="signal brut", hovertemplate="%{x:.3f} s : %{y:.1f} dB<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Scattergl(x=s["t"], y=s["ly"], mode="lines", line=dict(color=C["cyan"], width=1.4),
                               name="filtre adapté", hovertemplate="%{x:.3f} s · %{customdata:.2f} km : "
                                                                   "%{y:.1f} dB<extra></extra>",
                               customdata=np.asarray(s["t"]) * c_m / 2000), row=1, col=1)
    if s["thr"] is not None:
        fig.add_trace(go.Scattergl(x=s["t"], y=s["thr"], mode="lines", name="seuil CFAR",
                                   line=dict(color=C["amber"], width=1, dash="dot"), hoverinfo="skip"),
                      row=1, col=1)
    for d in res["detections"]:
        fig.add_trace(go.Scatter(x=[d["t"]], y=[d["level"] + 3], mode="markers", showlegend=False,
                                 marker=dict(symbol="triangle-down", size=11, color=C["lime"]),
                                 hovertemplate=f"Détection · {d['r_km']:.2f} km<extra></extra>"), row=1, col=1)
    # Zooms
    fig.add_trace(go.Scattergl(x=s["t_re"], y=s["re_z"], mode="lines", showlegend=False,
                               line=dict(color=C["violet"], width=1),
                               hovertemplate="%{x:.4f} s<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scattergl(x=s["tz"], y=s["lyz"], mode="lines", showlegend=False,
                               line=dict(color=C["cyan"], width=1.6),
                               hovertemplate="%{x:.4f} s : %{y:.1f} dB<extra></extra>"), row=2, col=2)
    if s["thr_z"] is not None:
        fig.add_trace(go.Scattergl(x=s["tz"], y=s["thr_z"], mode="lines", showlegend=False,
                                   line=dict(color=C["amber"], width=1, dash="dot"), hoverinfo="skip"),
                      row=2, col=2)
    # Arrivées attendues
    for a in res["arrivals"][:8]:
        fig.add_vline(x=a["t"], line=dict(color="rgba(163,230,53,0.35)", width=1, dash="dot"), row=2, col=2)
    top = max(np.max(s["ly"]), np.max(s["lx"])) + 6
    low = s["floor"] - 3 if res["ideal"] else float(np.percentile(s["ly"], 2)) - 6
    fig.update_yaxes(range=[low, top], title_text="dB re 1 µPa", row=1, col=1)
    fig.update_yaxes(title_text="Re{x} (µPa)", row=2, col=1)
    fig.update_yaxes(range=[low, top], title_text="dB", row=2, col=2)
    fig.update_xaxes(title_text="Temps depuis l'émission (s)", row=1, col=1)
    fig.update_xaxes(title_text="Temps (s)", row=2, col=1)
    fig.update_xaxes(title_text="Temps (s)", row=2, col=2)
    for a in fig.layout.annotations[:3]:
        a.font = dict(size=12, color=C["text"])
    _style(fig, height=560, margin=dict(l=60, r=15, t=40, b=45))
    fig.update_layout(legend=dict(orientation="h", y=1.07, x=1, xanchor="right"))
    return fig


def ping_budget_figure(res):
    """Équation du sonar en cascade : SL - TL + TS - TL = EL (et bruit si actif)."""
    b = res["budget"]
    x = ["SL<br>niveau source", "− TL<br>aller", "+ TS<br>cible", "− TL<br>retour", "EL<br>écho reçu"]
    y = [b["SL"], -b["TL"], b["TS"], -b["TL"], 0]
    fig = go.Figure(go.Waterfall(
        x=x, y=y, measure=["absolute", "relative", "relative", "relative", "total"],
        text=[f"{b['SL']:.0f}", f"−{b['TL']:.1f}", f"+{b['TS']:.1f}", f"−{b['TL']:.1f}", f"{b['EL']:.1f}"],
        textposition="outside", connector=dict(line=dict(color="rgba(148,163,184,0.4)", width=1)),
        increasing=dict(marker=dict(color=C["lime"])), decreasing=dict(marker=dict(color=C["rose"])),
        totals=dict(marker=dict(color=C["cyan"])), hoverinfo="skip"))
    if "NL_B" in b:
        fig.add_hline(y=b["NL_B"], line=dict(color=C["amber"], dash="dash"),
                      annotation_text=f"bruit dans la bande (NL+10logB−DI) {b['NL_B']:.1f} dB",
                      annotation_position="top left", annotation_font=dict(color=C["amber"], size=11))
    fig.update_layout(title=dict(text="Bilan sonar (dB re 1 µPa)", x=0.01, font=dict(size=13)),
                      showlegend=False)
    fig.update_yaxes(range=[0, b["SL"] * 1.12], title="dB")
    _style(fig, height=400, margin=dict(l=55, r=15, t=36, b=50))
    return fig


# ---------------------------------------------------------------------------
# Écran PPI (vue « radar »)
# ---------------------------------------------------------------------------
SONAR_GREEN = [[0.0, "#000a04"], [0.30, "#022b14"], [0.55, "#0a8a3c"],
               [0.80, "#8dfc5e"], [1.0, "#fffbd1"]]


def ppi_figure(res, data, env, ship, sub, ax_km, img, land, title=None, height=560, show_det=True):
    R = data["rmax"] / 1000
    zmin, zmax = data["zrange"]

    fig = go.Figure()
    fig.add_shape(type="circle", x0=-R, x1=R, y0=-R, y1=R, fillcolor="#000a04",
                  line=dict(color="rgba(141,252,94,0.5)", width=1.5), layer="below")
    fig.add_trace(go.Heatmap(
        x=ax_km, y=ax_km, z=np.round(img, 1), colorscale=SONAR_GREEN, zmin=zmin, zmax=zmax,
        colorbar=dict(title=dict(text=data["unit"], side="right"), thickness=10, len=0.7, outlinewidth=0),
        hovertemplate="E %{x:.2f} km · N %{y:.2f} km<br>%{z:.0f} " + data["unit"] + "<extra></extra>"))
    if land.any():
        fig.add_trace(go.Heatmap(
            x=ax_km, y=ax_km, z=np.where(land, 1.0, np.nan), showscale=False, hoverinfo="skip",
            colorscale=[[0, "#3b4252"], [1, "#3b4252"]], opacity=0.95))

    # Cercles de distance
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 50) if R / s <= 6)
    t = np.linspace(0, 2 * np.pi, 181)
    for k in np.arange(step, R + 1e-9, step):
        fig.add_trace(go.Scatter(x=k * np.sin(t), y=k * np.cos(t), mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(141,252,94,0.22)", width=1)))
        fig.add_annotation(x=k * np.sin(np.radians(15)), y=k * np.cos(np.radians(15)), showarrow=False,
                           text=f"{k:g} km", font=dict(size=10, color="rgba(141,252,94,0.65)"))
    # Rayons de relèvement
    for b in range(0, 360, 30):
        s_, c_ = np.sin(np.radians(b)), np.cos(np.radians(b))
        fig.add_trace(go.Scatter(x=[0, R * s_], y=[0, R * c_], mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(141,252,94,0.12)", width=1)))
        fig.add_annotation(x=1.07 * R * s_, y=1.07 * R * c_, showarrow=False, text=f"{b:03d}",
                           font=dict(size=11, color="rgba(141,252,94,0.8)"))
    # Zone aveugle : pendant l'émission (c·T/2), puis jusqu'à la fin de la marge où le CFAR est coupé
    Tp = res["params"]["Tp"]
    r_tx, r_cut = 1.5 * Tp / 2, 1.5 * (Tp + 0.2)                  # km (c ≈ 1 500 m/s)
    fig.add_shape(type="circle", x0=-r_cut, x1=r_cut, y0=-r_cut, y1=r_cut, layer="above",
                  fillcolor="rgba(248,113,113,0.10)", line=dict(color="rgba(248,113,113,0.8)", width=1.2, dash="dash"))
    fig.add_shape(type="circle", x0=-r_tx, x1=r_tx, y0=-r_tx, y1=r_tx, layer="above",
                  fillcolor="rgba(248,113,113,0.25)", line=dict(color="rgba(248,113,113,0.9)", width=1))
    fig.add_annotation(x=0, y=-r_cut, yshift=-9, showarrow=False, font=dict(size=10, color="#fca5a5"),
                       text=f"zone aveugle {r_cut:.2f} km (émission c·T/2 = {r_tx * 1000:.0f} m + marge)")
    # Cap de la frégate
    hs_, hc_ = np.sin(np.radians(ship["heading"])), np.cos(np.radians(ship["heading"]))
    fig.add_trace(go.Scatter(x=[0, R * hs_], y=[0, R * hc_], mode="lines", hoverinfo="skip",
                             line=dict(color="rgba(251,191,36,0.7)", width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", hoverinfo="skip",
                             marker=dict(symbol="arrow-wide", angle=ship["heading"], size=16,
                                         color=C["amber"], line=dict(color="#000", width=1))))
    # Détections CFAR (faisceau sur la cible)
    brg = np.radians(res["geo"]["bearing"])
    if show_det and res["detections"]:
        rd = np.array([d["r_km"] for d in res["detections"]])
        fig.add_trace(go.Scatter(
            x=rd * np.sin(brg), y=rd * np.cos(brg), mode="markers", name="détections",
            marker=dict(symbol="square-open", size=13, color=C["lime"], line=dict(width=2)),
            hovertemplate="Détection · %{customdata:.2f} km<extra></extra>", customdata=rd))
    # Position vraie du sous-marin
    dk = res["geo"]["dist"] / 1000
    fig.add_trace(go.Scatter(
        x=[dk * np.sin(brg)], y=[dk * np.cos(brg)], mode="markers+text", text=["  position vraie"],
        textposition="middle right", textfont=dict(size=10, color="rgba(34,211,238,0.8)"),
        marker=dict(symbol="circle-open", size=18, color="rgba(34,211,238,0.8)", line=dict(width=1.5)),
        hovertemplate=f"Sous-marin (vérité) · {dk:.2f} km · {res['geo']['bearing']:.0f}°<extra></extra>"))

    lim = 1.13 * R
    fig.update_layout(showlegend=False,
                      title=dict(text=title or (f"Écran PPI · {res['params']['f0'] / 1000:.1f} kHz · "
                                                f"portée {R:.1f} km"), x=0.01, font=dict(size=13)))
    fig.update_xaxes(range=[-lim, lim], visible=False)
    fig.update_yaxes(range=[-lim, lim], visible=False, scaleanchor="x", scaleratio=1)
    _style(fig, height=height, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# ---------------------------------------------------------------------------
# Zoom pédagogique sur la grille de calcul autour du sous-marin
# ---------------------------------------------------------------------------
def grid_zoom_figure(res, sub):
    g, m = res["grid"], res["method"]
    dr, dz = m["dr"], m["dz"]
    rt, zt = res["geo"]["dist"], sub["depth"]
    hw_r = max(7 * dr, 2.5 * m["wr"])
    hw_z = max(7 * dz, 2.5 * m["wz"])
    r0, r1 = rt - hw_r, rt + hw_r
    z0, z1 = max(zt - hw_z, 0.0), zt + hw_z
    ir = (g["r"] >= r0 - dr) & (g["r"] <= r1 + dr)
    iz = (g["z"] >= z0 - dz) & (g["z"] <= z1 + dz)

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        x=g["r"][ir], y=g["z"][iz], z=g["tl"][np.ix_(iz, ir)], colorscale=TL_SCALE,
        zsmooth=False, colorbar=dict(title=dict(text="TL (dB)", side="right"), thickness=10, len=0.8),
        hovertemplate="cellule centrée en r = %{x:.0f} m, z = %{y:.0f} m<br>TL = %{z:.1f} dB<extra></extra>"))
    # Lignes de la grille
    re_ = np.arange(np.floor(r0 / dr) * dr, r1 + dr, dr)
    ze_ = np.arange(np.floor(z0 / dz) * dz, z1 + dz, dz)
    gx, gy = [], []
    for x in re_:
        gx += [x, x, None]; gy += [z0, z1, None]
    for y in ze_:
        gx += [r0, r1, None]; gy += [y, y, None]
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", hoverinfo="skip",
                             line=dict(color="rgba(255,255,255,0.35)", width=0.6)))
    # Rayons de l'éventail et trajets propres
    for r, z, *_ in res["rays"]:
        fig.add_trace(go.Scatter(x=r, y=z, mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(255,255,255,0.55)", width=0.8)))
    for i, ge in enumerate(res["eigen"][:6]):
        pr, pz = ge["path"]
        fig.add_trace(go.Scatter(x=pr, y=pz, mode="lines+markers", marker=dict(size=4),
                                 line=dict(color=PATH_COLORS[i % len(PATH_COLORS)], width=2.2),
                                 name=_path_label(ge), hoverinfo="skip"))
    # Fenêtre de collecte autour de la cible
    fig.add_shape(type="rect", x0=rt - m["wr"], x1=rt + m["wr"], y0=zt - m["wz"], y1=zt + m["wz"],
                  line=dict(color="white", width=2, dash="dash"))
    fig.add_annotation(x=rt + m["wr"], y=zt - m["wz"], xanchor="left", yanchor="bottom", showarrow=False,
                       text=f"fenêtre cible ±{m['wr']:.0f} m × ±{m['wz']:.0f} m",
                       font=dict(color="white", size=11))
    fig.add_trace(go.Scatter(x=[rt], y=[zt], mode="markers", hoverinfo="skip",
                             marker=dict(symbol="diamond-wide", size=16, color="white",
                                         line=dict(color=C["cyan"], width=2))))
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.18, x=0, yanchor="top"),
                      title=dict(text=f"Zoom sur la grille autour du sous-marin · cellules "
                                      f"{dr:.0f} m × {dz:.1f} m", x=0.01, font=dict(size=13)))
    for tr in fig.data:
        if tr.name is None:
            tr.showlegend = False
    fig.update_xaxes(range=[r0, r1], title="Distance depuis la frégate (m)")
    fig.update_yaxes(range=[z1, z0], title="Profondeur (m)")
    _style(fig, height=460, margin=dict(l=60, r=15, t=36, b=40))
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0, yanchor="top"))
    return fig


# ---------------------------------------------------------------------------
# Comparaison de deux pings (référence figée / ping courant)
# ---------------------------------------------------------------------------
def _tl_at_depth(res, depth):
    g = res["grid"]
    k = int(np.argmin(np.abs(g["z"] - depth)))
    return g["r"] / 1000, g["tl"][k]


def compare_figure(ref, cur, label_ref, label_cur, sub_depth):
    fig = make_subplots(
        rows=1, cols=3, column_widths=[0.22, 0.39, 0.39], horizontal_spacing=0.07,
        subplot_titles=("Célérité à la frégate (m/s)",
                        f"Pertes TL à {sub_depth:.0f} m en fonction de la distance",
                        "Signal reçu après filtre adapté"))
    styles = ((ref, label_ref, C["muted"], "dash"), (cur, label_cur, C["cyan"], "solid"))
    zlim = 0.0
    for res, lab, col, dash in styles:
        prof = res["method"]["ray_profile"]
        z, c = prof["z"], sound_speed_mackenzie(prof["T"], prof["S"], prof["z"])
        zl = min(float(res["method"]["zmax"]), max(400.0, 3 * sub_depth))
        zlim = max(zlim, zl)
        m = z <= zl
        fig.add_trace(go.Scatter(x=c[m], y=z[m], mode="lines", name=lab, legendgroup=lab,
                                 line=dict(color=col, width=2.2, dash=dash),
                                 hovertemplate="%{y:.0f} m : %{x:.1f} m/s<extra>" + lab + "</extra>"),
                      row=1, col=1)
        r, tl = _tl_at_depth(res, sub_depth)
        fig.add_trace(go.Scatter(x=r, y=tl, mode="lines", name=lab, legendgroup=lab, showlegend=False,
                                 line=dict(color=col, width=2, dash=dash),
                                 hovertemplate="%{x:.2f} km : TL %{y:.1f} dB<extra>" + lab + "</extra>"),
                      row=1, col=2)
        fig.add_trace(go.Scatter(x=[res["geo"]["dist"] / 1000], y=[res["budget"]["TL"]], mode="markers",
                                 showlegend=False, legendgroup=lab,
                                 marker=dict(symbol="diamond", size=11, color=col, line=dict(color="white", width=1)),
                                 hovertemplate="sous-marin : TL %{y:.1f} dB<extra>" + lab + "</extra>"),
                      row=1, col=2)
        s = res["series"]
        rk = np.asarray(s["t"]) * 1500 / 2000
        fig.add_trace(go.Scattergl(x=rk, y=s["ly"], mode="lines", showlegend=False, legendgroup=lab,
                                   line=dict(color=col, width=1.4, dash=dash),
                                   hovertemplate="%{x:.2f} km : %{y:.1f} dB<extra>" + lab + "</extra>"),
                      row=1, col=3)
    fig.update_yaxes(range=[zlim, 0], title_text="Profondeur (m)", row=1, col=1)
    fig.update_yaxes(autorange="reversed", title_text="TL (dB)", row=1, col=2)
    fig.update_yaxes(title_text="dB re 1 µPa", row=1, col=3)
    fig.update_xaxes(title_text="c (m/s)", row=1, col=1)
    fig.update_xaxes(title_text="Distance (km)", row=1, col=2)
    fig.update_xaxes(title_text="Distance équivalente c·t/2 (km)", row=1, col=3)
    for a in fig.layout.annotations[:3]:
        a.font = dict(size=12, color=C["text"])
    _style(fig, height=440, margin=dict(l=60, r=15, t=50, b=45))
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0, yanchor="bottom"))
    return fig


# ---------------------------------------------------------------------------
# Pertes en fonction de la profondeur, à la distance du sous-marin
# ---------------------------------------------------------------------------
def tl_depth_figure(res, sub, ref=None, label_ref="référence"):
    """Où le son arrive-t-il, à la distance du sous-marin ? TL(z) à r = distance, et c(z) à la source."""
    g = res["grid"]
    dist = res["geo"]["dist"]
    j = int(np.argmin(np.abs(g["r"] - dist)))
    j0, j1 = max(j - 1, 0), min(j + 2, len(g["r"]))
    zb_t = float(np.interp(dist, res["section"]["r"], res["section"]["zb"]))
    zlim = min(zb_t, max(4 * sub["depth"], 600.0))
    m = g["z"] <= zlim
    tl = np.nanmean(g["tl"][:, j0:j1], axis=1)

    prof = res["method"]["ray_profile"]
    zc = prof["z"]
    cc = sound_speed_mackenzie(prof["T"], prof["S"], zc)
    mc = zc <= zlim
    kmin = int(np.argmin(np.where(mc, cc, np.inf)))
    z_src = res["params"]["z_src"]

    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.32, 0.68], horizontal_spacing=0.04,
                        subplot_titles=("Célérité à la source (m/s)",
                                        f"Pertes TL à {dist / 1000:.2f} km selon la profondeur"))
    fig.add_trace(go.Scatter(x=cc[mc], y=zc[mc], mode="lines", line=dict(color=C["cyan"], width=2.2),
                             hovertemplate="%{y:.0f} m : %{x:.1f} m/s<extra></extra>", showlegend=False),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=[cc[kmin]], y=[zc[kmin]], mode="markers+text", text=[f"  minimum {zc[kmin]:.0f} m"],
                             textposition="middle right", textfont=dict(size=11, color=C["cyan"]),
                             marker=dict(size=9, color=C["cyan"]), hoverinfo="skip", showlegend=False),
                  row=1, col=1)
    if ref is not None:
        gr = ref["grid"]
        jr = int(np.argmin(np.abs(gr["r"] - ref["geo"]["dist"])))
        tlr = np.nanmean(gr["tl"][:, max(jr - 1, 0):jr + 2], axis=1)
        mr = gr["z"] <= zlim
        fig.add_trace(go.Scatter(x=tlr[mr], y=gr["z"][mr], mode="lines", name=label_ref,
                                 line=dict(color=C["muted"], width=1.8, dash="dash"),
                                 hovertemplate="%{y:.0f} m : TL %{x:.1f} dB<extra>" + label_ref + "</extra>"),
                      row=1, col=2)
    fig.add_trace(go.Scatter(x=tl[m], y=g["z"][m], mode="lines", name="ping courant",
                             line=dict(color=C["amber"], width=2.4), fill="tozerox",
                             fillcolor="rgba(251,191,36,0.06)",
                             hovertemplate="%{y:.0f} m : TL %{x:.1f} dB<extra></extra>"), row=1, col=2)
    fig.add_trace(go.Scatter(x=[res["budget"]["TL"]], y=[sub["depth"]], mode="markers+text",
                             text=[f"  sous-marin {sub['depth']:.0f} m"], textposition="middle right",
                             textfont=dict(size=11, color="white"), showlegend=False,
                             marker=dict(symbol="diamond-wide", size=16, color="#e11d48",
                                         line=dict(color="white", width=2)),
                             hovertemplate="Sous-marin · TL %{x:.1f} dB<extra></extra>"), row=1, col=2)
    sh = g.get("shadow")
    if sh is not None:
        col_sh = sh[:, j0:j1].any(axis=1) & m
        k = 0
        dz_ = float(g["z"][1] - g["z"][0])
        while k < len(col_sh):
            if col_sh[k]:
                k1 = k
                while k1 + 1 < len(col_sh) and col_sh[k1 + 1]:
                    k1 += 1
                fig.add_hrect(y0=g["z"][k] - dz_ / 2, y1=g["z"][k1] + dz_ / 2, fillcolor="rgba(71,85,105,0.45)",
                              line_width=0, row=1, col=2, annotation_text="ombre", annotation_position="right",
                              annotation_font=dict(size=10, color="#fde68a"))
                k = k1 + 1
            else:
                k += 1
    for col in (1, 2):
        fig.add_hline(y=z_src, line=dict(color=C["amber"], dash="dot", width=1), row=1, col=col)
        fig.add_hline(y=zc[kmin], line=dict(color=C["cyan"], dash="dot", width=1), row=1, col=col)
    fig.add_annotation(x=1, xref="x2 domain", y=z_src, yref="y", xanchor="right", yanchor="bottom",
                       showarrow=False, text=f"émetteur {z_src:.0f} m", font=dict(size=10, color=C["amber"]))
    lo = float(np.nanmin(tl[m])) - 5 if np.isfinite(tl[m]).any() else 40
    fig.update_xaxes(range=[lo, lo + 60], title_text="TL (dB) · à gauche = le son arrive bien", row=1, col=2)
    fig.update_xaxes(title_text="c (m/s)", row=1, col=1)
    fig.update_yaxes(range=[zlim, 0], title_text="Profondeur (m)", row=1, col=1)
    for a in fig.layout.annotations[:2]:
        a.font = dict(size=12, color=C["text"])
    _style(fig, height=480, margin=dict(l=60, r=15, t=45, b=45))
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
    return fig


# ---------------------------------------------------------------------------
# Détection par IA : écrans ronds (image analysée, Grad-CAM, exemples d'entraînement)
# ---------------------------------------------------------------------------
def _disk_frame(fig, row, col, R=8.0):
    """Cercles de distance tous les 2 km, frégate au centre, axes masqués, échelle égale."""
    t = np.linspace(0, 2 * np.pi, 121)
    for k in np.arange(2, R + 0.1, 2):
        fig.add_trace(go.Scatter(x=k * np.sin(t), y=k * np.cos(t), mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="rgba(141,252,94,0.25)", width=1)), row=row, col=col)
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(symbol="triangle-up", size=10, color=C["amber"])), row=row, col=col)


def _disk_axes(fig, n_cols, R=8.0):
    for c in range(1, n_cols + 1):
        sfx = "" if c == 1 else str(c)
        fig.update_xaxes(range=[-R * 1.05, R * 1.05], visible=False, row=1, col=c)
        fig.update_yaxes(range=[-R * 1.05, R * 1.05], visible=False, scaleanchor=f"x{sfx}", scaleratio=1,
                         row=1, col=c)


def ia_figure(a):
    """a : résultat de ml.infer.analyse. Écran rond analysé + Grad-CAM, mêmes repères."""
    from ml.viz import disk_axis_km, polar_to_xy_km, bins_to_xy_km, to_disk
    ax = disk_axis_km()
    img = to_disk(np.clip(a["img_db"], -5, 35))
    has_cam = a.get("cam") is not None
    n = 2 if has_cam else 1
    fig = make_subplots(rows=1, cols=n, horizontal_spacing=0.04,
                        subplot_titles=(("① Écran sonar analysé (frégate au centre, nord en haut)",
                                         "② Grad-CAM : en rouge, ce qui a décidé le réseau") if has_cam
                                        else ("① Écran sonar analysé (frégate au centre, nord en haut)",)))
    fig.add_trace(go.Heatmap(x=ax, y=ax, z=img, colorscale=SONAR_GREEN, zmin=-3, zmax=22, hoverongaps=False,
                             colorbar=dict(title=dict(text="dB au-dessus du bruit", side="right"), thickness=10,
                                           len=0.75, x=1.02),
                             hovertemplate="%{z:.0f} dB<extra></extra>"), row=1, col=1)
    if has_cam:
        fig.add_trace(go.Heatmap(x=ax, y=ax, z=img, colorscale="gray", zmin=-3, zmax=22, showscale=False,
                                 hoverinfo="skip"), row=1, col=2)
        fig.add_trace(go.Heatmap(x=ax, y=ax, z=to_disk(a["cam"]), zmin=0, zmax=1, showscale=False,
                                 hoverongaps=False,
                                 colorscale=[[0, "rgba(251,191,36,0)"], [0.35, "rgba(251,191,36,0.25)"],
                                             [1, "rgba(244,63,94,0.85)"]],
                                 hovertemplate="importance %{z:.2f}<extra></extra>"), row=1, col=2)
    t = a["truth"]
    for col in range(1, n + 1):
        _disk_frame(fig, 1, col)
        if t["in_image"]:
            x0, y0 = polar_to_xy_km(t["sub_brg"], t["sub_r"])
            fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers+text", text=["sous-marin"],
                                     textposition="top center", textfont=dict(color=C["cyan"], size=11),
                                     marker=dict(symbol="circle-open", size=22, color=C["cyan"], line=dict(width=2)),
                                     showlegend=False, hoverinfo="skip"), row=1, col=col)
        for d in t["decoys"]:
            x0, y0 = polar_to_xy_km(d["brg"], d["r"])
            fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers+text", text=[d["kind"]],
                                     textposition="bottom center", textfont=dict(color="white", size=10),
                                     marker=dict(symbol="x-thin-open", size=14, color="white", line=dict(width=2)),
                                     showlegend=False, hoverinfo="skip"), row=1, col=col)
        c = a["cfar"]
        x0, y0 = bins_to_xy_km(c["brg_bin"], c["rng_bin"])
        fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", showlegend=False,
                                 marker=dict(symbol="square-open", size=18, color=C["lime"], line=dict(width=2)),
                                 hovertemplate="écho le plus fort (choix du CFAR)<extra></extra>"), row=1, col=col)
    _disk_axes(fig, n)
    for an in fig.layout.annotations:
        an.font = dict(size=12, color=C["text"])
    _style(fig, height=520, margin=dict(l=10, r=70, t=40, b=10))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def train_examples_figure(ex):
    """ex : liste de dicts (db [N_BRG, N_RNG], present, brg_bin, rng_bin, n_false) tirés du jeu d'entraînement."""
    from ml.viz import bins_to_xy_km, disk_axis_km, to_disk
    ax = disk_axis_km(160)
    titles = [("avec sous-marin" if e["present"] else "sans sous-marin") + f" · {e['n_false']} leurre(s)" for e in ex]
    fig = make_subplots(rows=1, cols=len(ex), horizontal_spacing=0.02, subplot_titles=titles)
    for i, e in enumerate(ex, start=1):
        fig.add_trace(go.Heatmap(x=ax, y=ax, z=to_disk(e["db"], 160), colorscale=SONAR_GREEN, zmin=-3, zmax=22,
                                 showscale=False, hoverinfo="skip"), row=1, col=i)
        _disk_frame(fig, 1, i)
        if e["present"] and e["brg_bin"] >= 0:
            x0, y0 = bins_to_xy_km(e["brg_bin"], e["rng_bin"])
            fig.add_trace(go.Scatter(x=[x0], y=[y0], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="circle-open", size=16, color="#fb7185", line=dict(width=2))),
                          row=1, col=i)
    _disk_axes(fig, len(ex))
    for an in fig.layout.annotations:
        an.font = dict(size=11, color=C["muted"])
    _style(fig, height=250, margin=dict(l=5, r=5, t=30, b=5))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


# ---------------------------------------------------------------------------
# Détection par IA v2 : chaîne à deux étages (CFAR puis CNN de vignettes)
# ---------------------------------------------------------------------------
CLASS_COLORS = {0: "#94a3b8", 1: C["cyan"], 2: C["amber"], 3: C["violet"]}
CLASS_SYMBOLS = {1: "circle-open", 2: "x-thin-open", 3: "diamond-open"}


def _polar_to_disk(img, R, npx=240):
    """[n_beams, n_cells] (0-360°, 0-R) -> image carrée, nord en haut, NaN hors du disque."""
    nb, nr = img.shape
    ax = np.linspace(-1.0, 1.0, npx)
    X, Y = np.meshgrid(ax, ax)
    r = np.hypot(X, Y)
    brg = np.degrees(np.arctan2(X, Y)) % 360.0
    out = np.asarray(img, float)[(brg / 360 * nb).astype(int) % nb, np.clip((r * nr).astype(int), 0, nr - 1)]
    out[r > 1] = np.nan
    return np.linspace(-R / 1000, R / 1000, npx), out


def _xy(brg, r):
    b = np.radians(brg)
    return r / 1000 * np.sin(b), r / 1000 * np.cos(b)


def ia2_screen_figure(a):
    """Étage 1 : écran complet, candidats numérotés (couleur = classe prédite), vérité en filigrane."""
    from ml.objects import CLASSES
    R = a["sig"]["R"]
    ax, img = _polar_to_disk(np.clip(a["screen_db"], -5, 40), R)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=ax, y=ax, z=img, colorscale=SONAR_GREEN, zmin=-3, zmax=30, hoverongaps=False,
                             colorbar=dict(title=dict(text="dB / bruit", side="right"), thickness=10, len=0.7),
                             hovertemplate="%{z:.0f} dB<extra></extra>"))
    t = np.linspace(0, 2 * np.pi, 121)
    step = 2 if R <= 10000 else 4
    for k in np.arange(step, R / 1000 + 0.01, step):
        fig.add_trace(go.Scatter(x=k * np.sin(t), y=k * np.cos(t), mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color="rgba(141,252,94,0.22)", width=1)))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(symbol="triangle-up", size=10, color=C["amber"])))
    # vérité : petits symboles discrets
    for o in a["objects"]:
        x, y = _xy(o["brg"], o["r"])
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False,
                                 marker=dict(symbol="cross-thin-open", size=9, color="rgba(255,255,255,0.7)",
                                             line=dict(width=1.5)),
                                 hovertemplate=f"vérité : {CLASSES[o['kind']]} · {o['snr']:.0f} dB<extra></extra>"))
    for i, c in enumerate(a["cands"], 1):
        x, y = _xy(c["brg"], c["r"])
        k = c.get("pred")
        col = CLASS_COLORS.get(k, "white") if k is not None else "white"
        lab = f"{i}" + (f" · {CLASSES[k]}" if k is not None else "")
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[lab], textposition="top center",
                                 textfont=dict(color=col, size=12), showlegend=False,
                                 marker=dict(symbol="square-open", size=20, color=col, line=dict(width=2)),
                                 hovertemplate=f"candidat {i} · {c['db']:.0f} dB<extra></extra>"))
    lim = R / 1000 * 1.05
    fig.update_xaxes(range=[-lim, lim], visible=False)
    fig.update_yaxes(range=[-lim, lim], visible=False, scaleanchor="x", scaleratio=1)
    _style(fig, height=470, margin=dict(l=5, r=5, t=34, b=5))
    fig.update_layout(title=dict(text=f"① Étage 1 · CFAR : échos au-dessus de {a['sig'].get('det_db', 0):.1f} dB, Pfa 1e-5 par case (écran 0-{R / 1000:.0f} km)",
                                 font=dict(size=12, color=C["text"]), x=0.02))
    return fig


def ia2_patches_figure(a):
    """Étage 2 : vignette haute résolution de chaque candidat + probabilités par classe."""
    from ml.objects import CLASSES
    cands = a["cands"]
    n = len(cands)
    titles = []
    for i, c in enumerate(cands, 1):
        k = c.get("pred")
        titles.append(f"{i} · " + (f"{CLASSES[k]} ({c['probs'][k] * 100:.0f} %)" if k is not None else f"{c['db']:.0f} dB"))
    fig = make_subplots(rows=2, cols=n, row_heights=[0.68, 0.32], vertical_spacing=0.1, horizontal_spacing=0.03,
                        subplot_titles=titles + [""] * n)
    for i, c in enumerate(cands, 1):
        fig.add_trace(go.Heatmap(z=np.clip(c["patch_db"], -5, 45), x=np.linspace(-128, 128, 64),
                                 y=np.linspace(-16, 16, 32), colorscale=SONAR_GREEN, zmin=-3, zmax=30,
                                 showscale=False, hovertemplate="%{x:.0f} m · %{y:.0f}° · %{z:.0f} dB<extra></extra>"),
                      row=1, col=i)
        if "probs" in c:
            fig.add_trace(go.Bar(x=[s[:6] for s in CLASSES], y=c["probs"], showlegend=False,
                                 marker_color=[CLASS_COLORS[j] for j in range(4)],
                                 hovertemplate="%{x} : %{y:.2f}<extra></extra>"), row=2, col=i)
            fig.update_yaxes(range=[0, 1], showticklabels=(i == 1), row=2, col=i)
        fig.update_xaxes(showticklabels=False, row=1, col=i)
        fig.update_yaxes(showticklabels=(i == 1), row=1, col=i)
        fig.update_xaxes(tickfont=dict(size=9), row=2, col=i)
    for an, c in zip(fig.layout.annotations, cands):
        k = c.get("pred")
        an.font = dict(size=11, color=CLASS_COLORS.get(k, C["text"]) if k is not None else C["text"])
    _style(fig, height=360, margin=dict(l=40, r=10, t=30, b=30))
    fig.update_layout(bargap=0.25)
    return fig


# ---------------------------------------------------------------------------
# Vue zoomée, de dessus : frégate, sous-marin, ligne de visée
# ---------------------------------------------------------------------------
def zoom_figure(env, sub, ship, geo, towed=None, tp_ms=None):
    """Vue de dessus centrée sur la scène, axes en km depuis la frégate. Symboles agrandis."""
    lat0, lon0 = ship["lat"], ship["lon"]
    kx = M_PER_DEG_F * np.cos(np.radians(lat0)) / 1000.0
    ky = M_PER_DEG_F / 1000.0
    sx, sy = (sub["lon"] - lon0) * kx, (sub["lat"] - lat0) * ky
    d = geo["dist"] / 1000.0
    H = max(1.5, 0.62 * d + 0.6)                                  # demi-largeur de la fenêtre (km)
    cx, cy = sx / 2, sy / 2
    fig = go.Figure()
    # fond : bathymétrie locale
    i = np.nonzero((env.lon >= lon0 + (cx - 1.6 * H) / kx) & (env.lon <= lon0 + (cx + 1.6 * H) / kx))[0]
    j = np.nonzero((env.lat >= lat0 + (cy - 1.6 * H) / ky) & (env.lat <= lat0 + (cy + 1.6 * H) / ky))[0]
    if len(i) >= 2 and len(j) >= 2:
        i = np.arange(max(i[0] - 1, 0), min(i[-1] + 2, len(env.lon)))
        j = np.arange(max(j[0] - 1, 0), min(j[-1] + 2, len(env.lat)))
        Z = env.bathy[np.ix_(j, i)]
        fig.add_trace(go.Heatmap(x=(env.lon[i] - lon0) * kx, y=(env.lat[j] - lat0) * ky, z=Z, colorscale="deep",
                                 zsmooth="best", showscale=False, opacity=0.55, hoverinfo="skip"))
        # (pas de survol sur la bathymétrie : sinon le clic « attrape » la maille de 3 km au lieu de la grille de clic)
    # anneaux de distance autour de la frégate
    step = 1.0 if H <= 4 else (2.0 if H <= 9 else 5.0)
    t = np.linspace(0, 2 * np.pi, 181)
    for rk in np.arange(step, 2.5 * H, step):
        fig.add_trace(go.Scatter(x=rk * np.sin(t), y=rk * np.cos(t), mode="lines", hoverinfo="skip",
                                 line=dict(color="rgba(226,232,240,0.25)", width=1, dash="dot")))
        fig.add_annotation(x=rk * np.sin(np.pi / 4), y=rk * np.cos(np.pi / 4), text=f"{rk:g} km", showarrow=False,
                           font=dict(size=9, color="rgba(226,232,240,0.6)"))
    # zone aveugle autour du sonar (frégate ou remorqué) : c·(T + 0,2 s), comme la détection de l'appli
    if tp_ms:
        T = float(tp_ms) / 1000.0
        rb = 1.5 * (T + 0.2)
        ox, oy = ((towed["lon"] - lon0) * kx, (towed["lat"] - lat0) * ky) if towed is not None else (0.0, 0.0)
        fig.add_shape(type="circle", x0=ox - rb, x1=ox + rb, y0=oy - rb, y1=oy + rb,
                      fillcolor="rgba(248,113,113,0.15)", line=dict(color="rgba(248,113,113,0.85)", width=1.2, dash="dash"))
        fig.add_annotation(x=ox, y=oy - rb, yshift=-9, showarrow=False, font=dict(size=10, color="#fca5a5"),
                           text=f"zone aveugle {rb:.2f} km (T = {T * 1000:.0f} ms)")
    # ligne de visée
    fig.add_trace(go.Scatter(x=[0, sx], y=[0, sy], mode="lines", hoverinfo="skip",
                             line=dict(color=C["amber"], width=1.5, dash="dash")))
    fig.add_annotation(x=cx, y=cy, text=f"{d:.2f} km · relèvement {geo['bearing']:.0f}°", showarrow=False,
                       yshift=12, font=dict(size=11, color=C["amber"]), bgcolor="rgba(2,6,23,0.6)", borderpad=2)
    # sonar remorqué
    if towed is not None:
        tx, ty = (towed["lon"] - lon0) * kx, (towed["lat"] - lat0) * ky
        fig.add_trace(go.Scatter(x=[0, tx], y=[0, ty], mode="lines+markers", line=dict(color=C["amber"], width=1.2,
                                 dash="dot"), marker=dict(size=[0, 9], color=C["amber"]),
                                 hovertemplate=f"Sonar remorqué · {towed['depth']:.0f} m<extra></extra>"))
    # bâtiments (agrandis)
    L_sub = 0.16 * H * 1000
    L_ship = 0.18 * H * 1000

    def to_km(ox, oy):
        return lambda e, n: (ox + e / 1000.0, oy + n / 1000.0)
    for tr in _vessel_traces("ship", 0, 0, ship["heading"], L_ship, to_km(0.0, 0.0),
                             hover=f"Frégate · cap {ship['heading']:.0f}°"):
        fig.add_trace(tr)
    for tr in _vessel_traces("sub", 0, 0, sub["heading"], L_sub, to_km(sx, sy),
                             hover=f"Sous-marin · cap {sub['heading']:.0f}° · {sub['depth']:.0f} m"):
        fig.add_trace(tr)
    fig.add_annotation(x=0, y=0, text=f"Frégate · cap {ship['heading']:.0f}°", showarrow=False, yshift=-26,
                       font=dict(size=11, color="#fecaca"), bgcolor="rgba(2,6,23,0.65)", borderpad=2)
    fig.add_annotation(x=sx, y=sy, text=f"Sous-marin · cap {sub['heading']:.0f}° · {sub['depth']:.0f} m<br>"
                       f"vu sous l'aspect {geo['aspect']:.0f}°", showarrow=False, yshift=-30,
                       font=dict(size=11, color="#f8fafc"), bgcolor="rgba(2,6,23,0.65)", borderpad=2)
    fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f"↑ N · symboles agrandis ×{L_sub / SUB.longueur:.0f} · pointillés = sillage (le bâtiment avance vers l'avant)", font=dict(size=10, color=C["muted"]))
    # grille invisible pour les clics : on peut placer le sous-marin ou la frégate depuis cette vue
    # (un clic sur la bathymétrie renverrait le centre d'une maille de 3 km : trop grossier)
    # La vue est plus large que haute : la grille couvre toute la largeur visible (±2,6 H), pas seulement ±H.
    gx, gy = np.meshgrid(np.linspace(cx - 2.6 * H, cx + 2.6 * H, 157), np.linspace(cy - 1.05 * H, cy + 1.05 * H, 63))
    fig.add_trace(go.Scatter(x=gx.ravel(), y=gy.ravel(), mode="markers", customdata=["clic"] * gx.size,
                             marker=dict(size=10, opacity=0), hovertemplate="clic : placer ici<extra></extra>",
                             showlegend=False))
    fig.update_xaxes(range=[cx - H, cx + H], title="Est (km, depuis la frégate)", zeroline=False, showgrid=False)
    fig.update_yaxes(range=[cy - H, cy + H], title="Nord (km)", zeroline=False, showgrid=False,
                     scaleanchor="x", scaleratio=1)
    _style(fig, height=520, margin=dict(l=50, r=10, t=10, b=45))
    fig.update_layout(showlegend=False, plot_bgcolor=C["water"], hovermode="closest", clickmode="event")
    return fig


def zoom_click_latlon(click, ship):
    """Clic dans la vue zoomée (km Est/Nord depuis la frégate) -> (lat, lon), ou None si ce n'est pas la grille."""
    if not click or not click.get("points"):
        return None
    p = click["points"][0]
    if p.get("customdata") != "clic":
        return None
    kx = M_PER_DEG_F * np.cos(np.radians(ship["lat"])) / 1000.0
    ky = M_PER_DEG_F / 1000.0
    return ship["lat"] + float(p["y"]) / ky, ship["lon"] + float(p["x"]) / kx


def ia2_sas_figure(a):
    """Pour comparer : vignette PPI (ce que voit le CNN) et image SAS du même candidat, côte à côte."""
    from ml.objects import CLASSES
    rows = [(i, c) for i, c in enumerate(a["cands"], 1) if "sas" in c]
    titles = []
    for i, c in rows:
        sa = c["sas"]
        titles += [f"{i} · PPI, même échelle (1 faisceau = {sa['beam_m']:.0f} m ici) · {CLASSES[c['truth']]}",
                   f"{i} · SAS · résolution {sa['res_r']:.2g} m × {sa['res_az']:.1f} m"]
    fig = make_subplots(rows=len(rows), cols=2, subplot_titles=titles, horizontal_spacing=0.1,
                        vertical_spacing=0.08 if len(rows) > 1 else 0.1)
    for k, (i, c) in enumerate(rows, 1):
        # PPI : relèvement converti en mètres transverses pour avoir la même échelle que le SAS
        dx = np.radians(np.linspace(-16, 16, 32)) * c["r"]
        fig.add_trace(go.Heatmap(z=np.clip(c["patch_db"].T, -5, 45), y=np.linspace(-128, 128, 64), x=dx,
                                 colorscale=SONAR_GREEN, zmin=-3, zmax=30, showscale=False,
                                 hovertemplate="%{x:.0f} m · %{y:.0f} m · %{z:.0f} dB<extra></extra>"), row=k, col=1)
        sa = c["sas"]
        top = max(30.0, float(np.max(sa["db"])) - 3)               # dynamique de 40 dB sous le maximum
        fig.add_trace(go.Heatmap(z=np.clip(sa["db"], -5, 90), x=sa["x"], y=sa["rho"], colorscale=SONAR_GREEN,
                                 zmin=max(-3.0, top - 40), zmax=top, showscale=False,
                                 hovertemplate="%{x:.0f} m · %{y:.0f} m · %{z:.0f} dB<extra></extra>"), row=k, col=2)
        r_km = c["r"] / 1000
        ax1, ax2 = 2 * k - 1, 2 * k                                 # mêmes échelles en x et en y (carrés)
        n1, n2 = ("x" if ax1 == 1 else f"x{ax1}"), f"x{ax2}"
        grid = dict(dtick=20, showgrid=True)
        fig.update_xaxes(range=[-64, 64], row=k, col=1, title="travers (m) : gauche ← vu du sonar → droite", **grid)
        fig.update_yaxes(range=[-64, 64], row=k, col=1, scaleanchor=n1, scaleratio=1,
                         title=f"distance (m) · 0 = {r_km:.2f} km du sonar<br>↑ plus loin · ↓ plus près", **grid)
        fig.update_xaxes(range=[-64, 64], row=k, col=2,
                         title="travers (m) = le long de la route du porteur SAS", **grid)
        fig.update_yaxes(range=[-64, 64], row=k, col=2, scaleanchor=n2, scaleratio=1,
                         title=f"distance (m) · 0 = {r_km:.2f} km", **grid)
    _style(fig, height=640 * len(rows) + 60, margin=dict(l=80, r=10, t=40, b=50))
    return fig


def sas_map_figure(sa, sub_heading, clean=False, zmax=30.0, title=None, height=620, raw=False):
    """Image SAS en vue de dessus (Est/Nord), avec le contour réel du sous-marin et la direction du sonar.

    Échelle de couleur fixe, en dB au-dessus du niveau moyen du bruit : 0 dB = bruit, zmax = blanc.
    clean=True : même calcul sans bruit (signal seul), sur la même échelle."""
    g = sa["geo"]
    z = g["raw_en"] if raw else (g["db_clean"] if clean else g["db"])
    fig = go.Figure(go.Heatmap(x=g["east"], y=g["north"], z=np.clip(z, -10, 90), colorscale=SONAR_GREEN,
                               zmin=-5, zmax=zmax, showscale=True,
                               colorbar=dict(title=dict(text="dB / bruit", side="right"), thickness=10, len=0.6),
                               hovertemplate="Est %{x:.0f} m · Nord %{y:.0f} m · %{z:.0f} dB<extra></extra>"))
    px, py = _sub_plan(SUB.longueur)
    px = px * (SUB.diametre / 2) / (0.085 * SUB.longueur)        # proportions réelles (symbole de carte : grossi)
    e, n = _place(px, py, sub_heading)
    fig.add_trace(go.Scatter(x=e, y=n, mode="lines", line=dict(color="rgba(248,250,252,0.85)", width=1.4, dash="dot"),
                             hoverinfo="skip", name="contour réel"))
    # direction du sonar : flèche sur le bord de l'image, hors du sous-marin
    b = np.radians(g["bearing"])
    ux, uy = -np.sin(b), -np.cos(b)
    hw = float(g["east"][-1])
    k = 0.96 * hw / max(abs(ux), abs(uy))
    fig.add_annotation(x=k * ux, y=k * uy, ax=(k - 0.2 * hw) * ux, ay=(k - 0.2 * hw) * uy, xref="x", yref="y", axref="x",
                       ayref="y", showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=3, arrowcolor=C["amber"],
                       text="")
    to_sonar = (g["bearing"] + 180) % 360
    fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       align="left", font=dict(size=12, color="#e2e8f0"), bgcolor="rgba(2,6,23,0.75)", borderpad=4,
                       text=f"↑ Nord · flèche : sonar ({to_sonar:.0f}°)<br>"
                            f"pointillés : sous-marin réel (cap {sub_heading:.0f}°)")
    fig.update_xaxes(range=[-hw, hw], dtick=20, title="Est (m), centré sur le sous-marin", zeroline=False,
                     showgrid=True, gridcolor="rgba(148,163,184,0.15)", constrain="domain")
    fig.update_yaxes(range=[-hw, hw], dtick=20, constrain="domain", title="Nord (m)", zeroline=False, scaleanchor="x", scaleratio=1,
                     showgrid=True, gridcolor="rgba(148,163,184,0.15)")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(showlegend=False, title=dict(text=title or "Image SAS, vue de dessus (Est / Nord)", x=0.01,
                                                   font=dict(size=13)))
    return fig


def sas_raw_figure(sa, height=620):
    """① Données brutes : les pings successifs (après compression d'impulsion), avec le bruit, avant
    l'antenne synthétique. Chaque ligne = un ping ; l'objet occupe TOUTES les lignes : un ping seul ne
    sait pas où est l'objet le long de la route."""
    raw = sa["geo"]["raw"]
    fig = go.Figure(go.Heatmap(x=raw["raw_r"], y=raw["raw_u"], z=np.clip(raw["raw_db"], -10, 90),
                               colorscale=SONAR_GREEN, zmin=-5, zmax=30,
                               colorbar=dict(title=dict(text="dB / bruit", side="right"), thickness=10, len=0.6),
                               hovertemplate="distance %{x:.0f} m · porteur à %{y:.0f} m · %{z:.0f} dB<extra></extra>"))
    fig.update_xaxes(title="distance au sonar (m), 0 = écho du sous-marin", range=[raw["raw_r"][0], raw["raw_r"][-1]])
    fig.update_yaxes(title="position du porteur le long de sa route (m)")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(title=dict(text=f"① Brut : {len(raw['raw_u'])} pings avec bruit, avant traitement SAS",
                                 x=0.01, font=dict(size=13)))
    return fig


def sas_depth_figure(sa, height=520):
    """③ Formation de voies en site : niveau reçu selon la profondeur d'où semble venir l'écho.

    Chaque pic = un trajet. Pic dans l'eau = trajet direct (la vraie profondeur) ; pic au-dessus de la surface
    = reflet en surface ; pic sous le fond = reflet sur le fond."""
    g = sa["geo"]
    zb, zt, zs = g["z_bottom"], g["z_true"], g["z_sonar"]
    r = sa["cands"][0]["r"]
    fig = go.Figure()
    zmin, zmax = -max(300.0, 1.5 * zt), min(2 * zb + 200.0, 4000.0)
    fig.add_vrect(x0=zmin, x1=0, fillcolor="rgba(148,163,184,0.12)", line_width=0, layer="below",
                  annotation_text="au-dessus de la surface", annotation_position="top left",
                  annotation_font=dict(size=10, color=C["muted"]))
    fig.add_vrect(x0=zb, x1=zmax, fillcolor="rgba(120,80,40,0.18)", line_width=0, layer="below",
                  annotation_text="sous le fond", annotation_position="top right",
                  annotation_font=dict(size=10, color=C["muted"]))
    cols = [C["cyan"], C["amber"], C["violet"], "#34d399"]
    for k, e in enumerate(g["echoes"], 1):
        th, p = e["scan"]
        z = zs + r * np.tan(np.radians(th))
        m = (z > zmin) & (z < zmax)
        fig.add_trace(go.Scatter(x=z[m], y=p[m], mode="lines", name=f"écho {k}", line=dict(color=cols[(k - 1) % 4],
                                 width=2 if k == 1 else 1.2), hovertemplate="%{x:.0f} m · %{y:.1f} dB<extra></extra>"))
    fig.add_vline(x=zt, line=dict(color="white", dash="dot", width=1.5),
                  annotation_text=f"vrai sous-marin {zt:.0f} m", annotation_position="bottom right",
                  annotation_font=dict(size=11, color="white"))
    fig.update_xaxes(range=[zmin, zmax], title="profondeur d'où semble venir l'écho (m)  ·  0 = surface")
    fig.update_yaxes(range=[-25, 2], title="niveau relatif (dB)")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=1, xanchor="right"), title=dict(
        text=f"③ Profondeur : formation de voies en site (antenne verticale) · fond à {zb:.0f} m",
        x=0.01, font=dict(size=13)))
    return fig


# ---------------------------------------------------------------------------
# Chasse aux mines
# ---------------------------------------------------------------------------
SONAR_COPPER = [[0.0, "#000000"], [0.35, "#3b1d08"], [0.65, "#a8622a"], [1.0, "#ffe2b0"]]
MINE_COLORS = {"objet type mine": "#ef4444", "à vérifier": "#f59e0b", "fond / rocher": "#94a3b8"}


def mines_image_figure(sv, processed=True, show_truth=True, height=600, neutral=False, title=None):
    """Image du levé : distance au sol en horizontal (le drone est à gauche, hors image), route en vertical."""
    from sonar_tp.mines import KINDS
    img = sv["img"]["proc_db"] if processed else sv["img"]["raw_db"]
    z = img[::2, ::2]
    if processed:
        zmin, zmax = -15.0, 15.0
    else:
        zmin, zmax = float(np.percentile(z, 2)), float(np.percentile(z, 99.5))
    fig = go.Figure(go.Heatmap(x=sv["y"][::2], y=sv["x"][::2], z=z, colorscale=SONAR_COPPER, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=dict(text="dB / fond" if processed else "dB reçus", side="right"),
                                             thickness=10, len=0.7),
                               hovertemplate="distance %{x:.1f} m · route %{y:.1f} m · %{z:.0f} dB<extra></extra>"))
    if processed:
        for k, c in enumerate(sv["cands"], 1):
            col = "#e2e8f0" if neutral else MINE_COLORS[c["label"]]
            fig.add_trace(go.Scatter(x=[c["y"]], y=[c["x"]], mode="markers+text", text=[str(k)],
                                     textposition="top center", textfont=dict(color=col, size=12),
                                     marker=dict(symbol="square-open", size=22, color=col, line=dict(width=2)),
                                     hovertemplate=f"{k} · {c['label']} · hauteur {c['height']:.2f} m<extra></extra>",
                                     showlegend=False))
        if show_truth:
            for o in sv["objs"]:
                fig.add_trace(go.Scatter(x=[o["y"]], y=[o["x"]], mode="markers", showlegend=False,
                                         marker=dict(symbol="cross-thin-open", size=11,
                                                     color={"cyl": "#22d3ee", "cone": "#f472b6"}.get(o["kind"], "white"),
                                                     line=dict(width=2)),
                                         hovertemplate=f"vérité : {KINDS[o['kind']]} · {o['height']:.2f} m<extra></extra>"))
    fig.update_xaxes(title="distance au sol depuis la trace du drone (m) →", range=[sv["y"][0], sv["y"][-1]], constrain="domain")
    fig.update_yaxes(title="le long de la route (m)", range=[sv["x"][0], sv["x"][-1]], scaleanchor="x", scaleratio=1, constrain="domain")
    title = title or ("Image traitée : TVG + normalisation par le fond" if processed
                      else "Image brute : niveau reçu (il chute avec la distance)")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=13)), plot_bgcolor="#000000")
    return fig


def mines_geometry_figure(altitude, height=260):
    """Schéma de profil : le drone, le rayon qui rase le sommet d'un objet, et l'ombre derrière."""
    H, y1, h = altitude, 40.0, 0.6 * 6                                 # objet grossi ×6 pour la lisibilité
    y_end = y1 * H / (H - h)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 60], y=[0, 0], mode="lines", line=dict(color="#a8622a", width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[y1 - 1.5, y1 - 1.5, y1, y1], y=[0, h, h, 0], fill="toself", fillcolor=SUB_COLOR,
                             line=dict(color="white", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0, y_end], y=[H, 0], mode="lines", line=dict(color=C["amber"], dash="dash"),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[y1, y_end], y=[0, 0], mode="lines", line=dict(color="#020617", width=8),
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0], y=[H], mode="markers+text", text=["drone"], textposition="top right",
                             marker=dict(size=12, color=C["amber"]), hoverinfo="skip"))
    fig.add_annotation(x=(y1 + y_end) / 2, y=-1.2, text="ombre L", showarrow=False, font=dict(color="white"))
    fig.add_annotation(x=y1 - 0.8, y=h + 1.2, text="h", showarrow=False, font=dict(color="white"))
    fig.add_annotation(x=8, y=H / 2, text=f"H = {altitude:.0f} m", showarrow=False, font=dict(color=C["muted"]))
    fig.update_xaxes(title="distance au sol y (m)", range=[-2, 60])
    fig.update_yaxes(title="hauteur (m)", range=[-3, H + 4])
    _style(fig, height=height, margin=dict(l=50, r=10, t=30, b=40))
    fig.update_layout(showlegend=False, title=dict(text="Pourquoi l'ombre donne la hauteur : h = H · L / (y + L)",
                                                   x=0.01, font=dict(size=12)))
    return fig


def mines_view_figure(view, height=380, raw=False):
    """Image d'une passe supplémentaire (brute ou traitée), dans son propre repère, avec ses détections."""
    img = (view["img"]["raw_db"] if raw else view["img"]["proc_db"])[::2, ::2]
    zmin, zmax = (float(np.percentile(img, 2)), float(np.percentile(img, 99.5))) if raw else (-15, 15)
    fig = go.Figure(go.Heatmap(x=view["y"][::2], y=view["x"][::2], z=img, colorscale=SONAR_COPPER, zmin=zmin, zmax=zmax,
                               showscale=False,
                               hovertemplate="distance %{x:.1f} m · route %{y:.1f} m · %{z:.0f} dB<extra></extra>"))
    for c in ([] if raw else view["cands"]):
        col = "#e2e8f0"
        fig.add_trace(go.Scatter(x=[c["y"]], y=[c["x"]], mode="markers", showlegend=False,
                                 marker=dict(symbol="square-open", size=14, color=col, line=dict(width=2)),
                                 hovertemplate=f"{c['label']} · hauteur {c['height']:.2f} m<extra></extra>"))
    fig.update_xaxes(title="distance au sol (m) →", range=[view["y"][0], view["y"][-1]], constrain="domain")
    fig.update_yaxes(title="le long de la route (m)", range=[view["x"][0], view["x"][-1]], scaleanchor="x", scaleratio=1, constrain="domain")
    _style(fig, height=height, margin=dict(l=55, r=10, t=36, b=45))
    fig.update_layout(title=dict(text=view["name"], x=0.01, font=dict(size=12)), plot_bgcolor="#000000")
    return fig


def mines_scene_figure(sv, height=520):
    """Étape ① : le décor vu de dessus. Relief du fond, objets posés, routes du drone (une flèche par passe).
    Mêmes axes que les images sonar de la passe 1 : distance à sa route en horizontal, route en vertical."""
    from sonar_tp.mines import KINDS
    z = sv["relief"]
    fig = go.Figure(go.Heatmap(x=sv["relief_y"], y=sv["relief_x"], z=z, colorscale="Earth", reversescale=False,
                               zmin=float(np.percentile(z, 1)), zmax=float(np.percentile(z, 99.5)),
                               colorbar=dict(title=dict(text="relief (m)", side="right"), thickness=10, len=0.7),
                               hovertemplate="distance %{x:.1f} m · route %{y:.1f} m · %{z:.2f} m<extra></extra>"))
    # cylindre : barre orientée comme son axe ; tronconique : triangle ; rocher : rond
    marks = {"cyl": lambda os_: dict(symbol="line-ns", size=18, line=dict(width=7, color="#22d3ee"),
                                     angle=[float(np.degrees(o["angle"])) for o in os_]),
             "cone": lambda os_: dict(symbol="triangle-up", size=14, color="#f472b6",
                                      line=dict(width=1, color="#0b1426")),
             "rock": lambda os_: dict(symbol="circle", size=11, color="#f8fafc", line=dict(width=1, color="#0b1426"))}
    for kind in ("cyl", "cone", "rock"):
        os_ = [o for o in sv["objs"] if o["kind"] == kind]
        if os_:
            fig.add_trace(go.Scatter(x=[o["y"] for o in os_], y=[o["x"] for o in os_], mode="markers",
                                     name=KINDS[kind], marker=marks[kind](os_),
                                     customdata=[o["height"] for o in os_],
                                     hovertemplate=KINDS[kind] + " · %{customdata:.2f} m de haut<extra></extra>"))
    for i, v in enumerate(sv.get("views", [])):
        a, b = v["track"]
        col = C["amber"] if i == 0 else "#94a3b8"
        fig.add_trace(go.Scatter(x=[a[1], b[1]], y=[a[0], b[0]], mode="lines", showlegend=False,
                                 line=dict(color=col, width=3 if i == 0 else 2, dash=None if i == 0 else "dash"),
                                 hoverinfo="skip"))
        fig.add_annotation(x=b[1], y=b[0], ax=a[1] + 0.8 * (b[1] - a[1]), ay=a[0] + 0.8 * (b[0] - a[0]),
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.5,
                           arrowcolor=col, text="")
        fig.add_annotation(x=(a[1] + b[1]) / 2, y=(a[0] + b[0]) / 2, text=f"passe {[1, 3, 2, 4][v['k']]}",
                           showarrow=False, font=dict(color=col, size=11), bgcolor="rgba(11,20,38,0.7)")
    fig.update_xaxes(title="distance à la route de la passe 1 (m) →", range=[-14, 122], constrain="domain")
    fig.update_yaxes(title="le long de la route (m)", range=[-14, 74], scaleanchor="x", scaleratio=1,
                     constrain="domain")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(title=dict(text="Le décor vu de dessus : relief, objets posés, routes du drone", x=0.01,
                                 font=dict(size=13)), plot_bgcolor="#000000",
                      legend=dict(orientation="h", y=1.0, x=0.99, xanchor="right", yanchor="bottom"))
    return fig


def mines_snippets_figure(cands, max_n=12, height=None):
    """Étape ③b : les vignettes reflet + ombre que voient les règles et l'IA, une par détection."""
    from sonar_tp.mines import PIX, SNIP_X, SNIP_Y
    cs = [c for c in cands if c.get("snip") is not None][:max_n]
    if not cs:
        return go.Figure()
    ncol = 4
    nrow = (len(cs) + ncol - 1) // ncol
    titles = []
    for k, c in enumerate(cs, 1):
        t = f"#{k} · " + (f"p(mine) = {c['p']:.2f}" if "p" in c else c["label"])
        titles.append(t)
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles, horizontal_spacing=0.03, vertical_spacing=0.12)
    xr = (np.arange(SNIP_Y) - 25) * PIX
    yr = (np.arange(SNIP_X) - SNIP_X // 2) * PIX
    for k, c in enumerate(cs):
        r, q = k // ncol + 1, k % ncol + 1
        fig.add_trace(go.Heatmap(x=xr, y=yr, z=c["snip"] * 15, colorscale=SONAR_COPPER, zmin=-15, zmax=15,
                                 showscale=False, hovertemplate="%{x:.1f} m · %{y:.1f} m · %{z:.0f} dB<extra></extra>"),
                      row=r, col=q)
        fig.update_xaxes(showticklabels=False, row=r, col=q)
        fig.update_yaxes(showticklabels=False, scaleanchor=f"x{k + 1 if k else ''}", row=r, col=q)
    for a, c in zip(fig.layout.annotations, cs):
        a.font = dict(size=11, color=MINE_COLORS[c["label"]])
    _style(fig, height=height or 170 * nrow + 40, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_layout(plot_bgcolor="#000000")
    return fig


def ia_inputs_figure(c, height=380):
    """Les deux images données au réseau (v3) pour un candidat, telles qu'il les reçoit :
    vignette PPI (32 faisceaux de 1° × 64 cases de 4 m) et vignette SAS idéalisée (64 × 64 pixels de 2 m).
    Distance en horizontal dans les deux, même échelle de couleur (dB au-dessus du bruit)."""
    from ml.sas import SAS_N, SAS_PIX
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, subplot_titles=[
        "Entrée 1 · vignette PPI : 32 faisceaux de 1° × 64 cases de 4 m",
        "Entrée 2 · vignette SAS idéalisée : 64 × 64 pixels de 2 m"])
    pb = c["patch_db"]
    fig.add_trace(go.Heatmap(z=np.clip(pb, -5, 45), x=np.linspace(-128, 128, pb.shape[1]),
                             y=(np.arange(pb.shape[0]) - pb.shape[0] / 2 + 0.5) * 1.0, colorscale=SONAR_GREEN,
                             zmin=-3, zmax=30, showscale=False,
                             hovertemplate="%{x:.0f} m · %{y:.0f}° · %{z:.0f} dB<extra></extra>"), row=1, col=1)
    sd = c["sas_db"]
    ax = (np.arange(SAS_N) - SAS_N / 2 + 0.5) * SAS_PIX
    fig.add_trace(go.Heatmap(z=np.clip(sd.T, -5, 90), x=ax, y=ax, colorscale=SONAR_GREEN, zmin=-3, zmax=30,
                             colorbar=dict(title=dict(text="dB / bruit", side="right"), thickness=10, len=0.8),
                             hovertemplate="%{x:.0f} m · %{y:.0f} m · %{z:.0f} dB<extra></extra>"), row=1, col=2)
    fig.update_xaxes(title="distance (m), 0 = écho", row=1, col=1)
    fig.update_yaxes(title="relèvement (°), 0 = écho", row=1, col=1)
    fig.update_xaxes(title="distance (m), 0 = écho", range=[-64, 64], row=1, col=2)
    fig.update_yaxes(title="travers (m)", range=[-64, 64], scaleanchor="x2", scaleratio=1, row=1, col=2)
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=C["cyan"])
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(plot_bgcolor="#000000")
    return fig


def _wrap_track(brg, y):
    """Coupe une trajectoire en relèvement là où elle passe de +180° à -180° (pas de trait à travers l'écran)."""
    bx, by = [], []
    for i, (b, t) in enumerate(zip(brg, y)):
        if i and abs(b - brg[i - 1]) > 180:
            bx.append(None); by.append(None)
        bx.append(b); by.append(t)
    return bx, by


def passive_waterfall_figure(w, height=600):
    """Waterfall passif relèvement-temps (BTR) : nord au centre, ligne la plus récente en haut."""
    tmin = w["t"] / 60.0
    fig = go.Figure(go.Heatmap(
        x=w["beams"], y=tmin, z=w["img"], colorscale=SONAR_GREEN, zmin=-2, zmax=12,
        colorbar=dict(title=dict(text="indice d = RSB·√(BT)", side="right"), thickness=10, len=0.8),
        hovertemplate="%{x:.0f}° · t = %{y:.1f} min · d = %{z:.1f}<extra></extra>"))
    cols = {"sous-marin": "#22d3ee", "cargo": "#f472b6"}
    shown = set()
    for o in w["truth"]:
        bx, by = _wrap_track(o["brg"], tmin)
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=cols[o["name"]], width=1.5, dash="dot"),
                                 name="vérité : " + o["name"], legendgroup=o["name"],
                                 showlegend=o["name"] not in shown, visible="legendonly", hoverinfo="skip"))
        shown.add(o["name"])
    fig.add_vline(x=0, line=dict(color="#fbbf24", width=1, dash="dash"),
                  annotation_text="N", annotation_position="top", annotation_font_color="#fbbf24")
    fig.update_xaxes(title="relèvement vrai (°) · 0 = nord, + = vers l'est", range=[-180, 180], dtick=30)
    fig.update_yaxes(title="temps (min) ↑ plus récent")
    _style(fig, height=height, margin=dict(l=60, r=10, t=40, b=50))
    fig.update_layout(plot_bgcolor="#000000", title=dict(text="Écoute passive : bruit reçu par faisceau, ligne après ligne",
                                                          font=dict(size=13)),
                      legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=11)),
                      legend_title_text="Cliquer pour afficher : ")
    return fig


def waterfall_figure(w, height=560):
    """Deux cascades côte à côte, même axe vertical (temps, le ping le plus récent en haut) :
    relèvement-temps (tout l'horizon) et distance-temps (secteur autour du sous-marin)."""
    from ml.objects import SCHOOL, SUB, WRECK
    tmin = w["t"] / 60.0
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, column_widths=[0.55, 0.45],
                        subplot_titles=["Relèvement-temps : tout l'horizon",
                                        f"Distance-temps : secteur ±{w['sector']:.0f}° autour de {w['brg0']:.0f}°"])
    fig.add_trace(go.Heatmap(x=w["beams"], y=tmin, z=w["bt"], colorscale=SONAR_GREEN, zmin=-3, zmax=30,
                             showscale=False, hovertemplate="%{x:.0f}° · t = %{y:.1f} min · %{z:.0f} dB<extra></extra>"),
                  row=1, col=1)
    fig.add_trace(go.Heatmap(x=w["r"] / 1000.0, y=tmin, z=w["rt"], colorscale=SONAR_GREEN, zmin=-3, zmax=30,
                             colorbar=dict(title=dict(text="dB / bruit", side="right"), thickness=10, len=0.8),
                             hovertemplate="%{x:.2f} km · t = %{y:.1f} min · %{z:.0f} dB<extra></extra>"),
                  row=1, col=2)
    names = {SUB: ("vérité : sous-marin", "#22d3ee"), WRECK: ("vérité : épave", "#f8fafc"),
             SCHOOL: ("vérité : banc de poissons", "#fbbf24")}
    shown = set()
    for o in w["truth"]:
        if o["kind"] not in names:
            continue
        name, col = names[o["kind"]]
        first = o["kind"] not in shown
        shown.add(o["kind"])
        bx, by = _wrap_track(o["brg"], tmin)
        fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", line=dict(color=col, width=1.5, dash="dot"),
                                 name=name, legendgroup=name, showlegend=first, visible="legendonly",
                                 hoverinfo="skip"), row=1, col=1)
        d = (np.asarray(o["brg"]) - w["brg0"] + 180.0) % 360.0 - 180.0
        if np.any(np.abs(d) <= w["sector"]):
            rr = np.where(np.abs(d) <= w["sector"], np.asarray(o["r"]) / 1000.0, np.nan)
            fig.add_trace(go.Scatter(x=rr, y=tmin, mode="lines", line=dict(color=col, width=1.5, dash="dot"),
                                     name=name, legendgroup=name, showlegend=False, visible="legendonly",
                                     hoverinfo="skip"), row=1, col=2)
    fig.update_xaxes(title="relèvement vrai (°) · 0 = nord", range=[-180, 180], dtick=45, row=1, col=1)
    fig.update_xaxes(title="distance (km)", range=[0, w["R"] / 1000.0], row=1, col=2)
    fig.update_yaxes(title="temps depuis le 1er ping (min) ↑ plus récent", row=1, col=1)
    _style(fig, height=height, margin=dict(l=60, r=10, t=50, b=50))
    fig.update_layout(plot_bgcolor="#000000", legend=dict(orientation="h", y=-0.14, x=0, font=dict(size=11)),
                      legend_title_text="Cliquer pour afficher : ")
    for a in fig.layout.annotations:
        a.font = dict(size=12)
    return fig
