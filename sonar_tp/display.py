"""
Écran PPI (Plan Position Indicator) : la vue « radar » d'un sonar actif.

La frégate est au centre, le nord en haut ; chaque faisceau (1°) affiche
la sortie du filtre adapté en fonction de la distance (r = c t / 2).

Modèle d'affichage :
  * l'écho du sous-marin est vu par chaque faisceau avec le gain du
    diagramme horizontal (aller-retour) : gaussien, -3 dB à ±bw_h/2,
    lobes secondaires à -30 dB ;
  * le bruit est indépendant d'un faisceau à l'autre (même niveau), tiré
    case par case (maximum du bruit sur la case distance).
La réverbération n'est pas encore modélisée : hors écho, l'écran ne montre que le bruit.
"""
from __future__ import annotations

import numpy as np

C_DISPLAY = 1500.0  # m/s, célérité de conversion temps -> distance


def _bin_peaks(y, n_per_bin, n_bins):
    """Valeur complexe au maximum de |y| dans chaque case distance."""
    m = n_bins * n_per_bin
    yy = np.zeros(m, dtype=complex)
    yy[:min(m, len(y))] = y[:m]
    yy = yy.reshape(n_bins, n_per_bin)
    k = np.argmax(np.abs(yy), axis=1)
    return yy[np.arange(n_bins), k]


def ppi_data(res, n_bins=500, bearing_step=1.0, seed=3):
    raw = res["raw"]
    fs = raw["fs"]
    rmax = raw["rmax"]
    p = res["params"]
    target_brg = res["geo"]["bearing"]

    n_samples = int(2 * rmax / C_DISPLAY * fs)
    n_per_bin = max(1, n_samples // n_bins)
    n_bins = max(1, min(n_bins, len(raw["y"]) // n_per_bin))
    r_centers = (np.arange(n_bins) + 0.5) * n_per_bin / fs * C_DISPLAY / 2

    bearings = np.arange(0, 360, bearing_step)
    d = (bearings - target_brg + 180) % 360 - 180
    gain_db = np.maximum(-3.0 * (d / (p["bw_h"] / 2)) ** 2, -30.0)   # aller
    g_amp = 10 ** (2 * gain_db / 20)                                  # aller-retour, en amplitude

    Ysig = _bin_peaks(raw["y_sig"], n_per_bin, n_bins)
    P = np.abs(g_amp[:, None] * Ysig[None, :]) ** 2

    sigma2 = raw["noise_mf"]
    rng = np.random.default_rng(seed)
    if sigma2 > 0:
        # bruit : maximum de n_per_bin tirages exponentiels (puissance d'un bruit complexe gaussien)
        u = rng.random((len(bearings), n_bins))
        noise_max = -np.log1p(-u ** (1.0 / n_per_bin)) * sigma2
        nz = np.sqrt(sigma2 / 2) * (rng.standard_normal(P.shape) + 1j * rng.standard_normal(P.shape))
        P = np.maximum(np.abs(g_amp[:, None] * Ysig[None, :] + nz) ** 2, noise_max)
    else:
        P = P + 10 ** (raw["floor"] / 10)
    return dict(bearings=bearings, r=r_centers, P_db=10 * np.log10(P), rmax=float(r_centers[-1]))


def ppi_image(data, env, ship, npx=420):
    """Rééchantillonne le PPI (faisceau, distance) sur une image cartésienne (est, nord)."""
    from .ship import offset

    R = data["rmax"]
    ax = np.linspace(-R, R, npx)
    X, Y = np.meshgrid(ax, ax)               # X : est, Y : nord (m)
    rr = np.hypot(X, Y)
    brg = np.degrees(np.arctan2(X, Y)) % 360
    step = data["bearings"][1] - data["bearings"][0]
    ib = np.round(brg / step).astype(int) % len(data["bearings"])
    ir = np.clip((rr / R * len(data["r"])).astype(int), 0, len(data["r"]) - 1)
    img = data["P_db"][ib, ir].astype(float)
    outside = rr > R
    img[outside] = np.nan

    # Terre (à partir de la bathymétrie)
    lat0, lon0 = ship["lat"], ship["lon"]
    lat = lat0 + Y / 111_195.0
    lon = lon0 + X / (111_195.0 * np.cos(np.radians(lat0)))
    fy = np.clip(np.round((lat - env.lat[0]) / (env.lat[1] - env.lat[0])).astype(int), 0, len(env.lat) - 1)
    fx = np.clip(np.round((lon - env.lon[0]) / (env.lon[1] - env.lon[0])).astype(int), 0, len(env.lon) - 1)
    inside_grid = ((lat >= env.lat[0]) & (lat <= env.lat[-1]) & (lon >= env.lon[0]) & (lon <= env.lon[-1]))
    land = np.isnan(env.bathy[fy, fx]) & inside_grid & ~outside
    img[land] = np.nan
    return ax / 1000.0, img, land
