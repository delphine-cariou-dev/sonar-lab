"""Figures Plotly de l'interface (thème sombre « console sonar »)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .physics import sound_speed_mackenzie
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
def map_figure(env, layer, sub):
    lay = LAYERS[layer]
    depth = sub["depth"] if layer in ("T", "S", "c") else 0.0
    Z = env.layer(layer, depth)
    title_depth = f" à {env.depth[np.argmin(np.abs(env.depth - depth))]:.0f} m" if layer in ("T", "S", "c") else ""

    fig = go.Figure()
    fig.add_trace(go.Heatmap(
        z=Z, x=env.lon, y=env.lat, colorscale=lay["cmap"],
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
    # Sous-marin
    fig.add_trace(go.Scatter(
        x=[sub["lon"]], y=[sub["lat"]], mode="markers", hoverinfo="skip",
        marker=dict(size=30, color="rgba(34,211,238,0.15)", line=dict(color=C["cyan"], width=1)),
    ))
    fig.add_trace(go.Scatter(
        x=[sub["lon"]], y=[sub["lat"]], mode="markers+text",
        marker=dict(symbol="arrow", size=17, angle=sub["heading"], color=C["cyan"],
                    line=dict(color="#020617", width=1.5)),
        text=[f"  {sub['depth']:.0f} m"], textposition="middle right",
        textfont=dict(color=C["cyan"], size=12),
        hovertemplate=f"Sous-marin<br>Immersion {sub['depth']:.0f} m · cap {sub['heading']:.0f}°<extra></extra>",
    ))
    lat_m = float(np.mean(env.lat))
    fig.update_layout(
        showlegend=False, dragmode="pan", clickmode="event",
        title=dict(text=f"{lay['label']}{title_depth}", x=0.01, y=0.985, font=dict(size=13)),
        plot_bgcolor=C["land"],
    )
    fig.update_xaxes(title="Longitude (°)", range=[env.lon[0], env.lon[-1]], constrain="domain")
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
def profile_figure(env, sub, info):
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
    fig.update_yaxes(title_text="Profondeur (m)", row=1, col=1)
    fig.update_yaxes(range=[fond * 1.02, 0])
    fig.update_layout(showlegend=False)
    for a in fig.layout.annotations[:3]:
        a.font = dict(size=12, color=C["text"])
    _style(fig, height=430, margin=dict(l=60, r=15, t=40, b=40))
    return fig
