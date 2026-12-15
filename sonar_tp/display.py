"""
Écran PPI (Plan Position Indicator) : la vue « radar » d'un sonar actif.

La frégate est au centre, le nord en haut ; chaque faisceau (1°) affiche
une grandeur en fonction de la distance (r = c t / 2, c = 1500 m/s).

Deux versions :
  * « brut »   : enveloppe |x(t)|² du signal reçu dans chaque faisceau, avant
                 tout traitement (bruit dans toute la bande d'échantillonnage) ;
  * « traité » : 1) filtre adapté (corrélation avec la réplique émise),
                 2) normalisation : division par le bruit local estimé par une
                    moyenne glissante en distance (cellules d'entraînement de part
                    et d'autre, cellules de garde autour de la case testée),
                 3) seuil CFAR -> détections.
                 L'affichage est alors en dB au-dessus du bruit local (RSB).

Modèle de faisceaux : l'écho est vu par chaque faisceau avec le gain aller-retour
du diagramme horizontal (gaussien, -3 dB à ±bw_h/2, lobes secondaires à -30 dB) ;
le bruit est indépendant d'un faisceau à l'autre. Pas encore de réverbération.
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


def _beams(series, sigma2, g_amp, n_per_bin, n_bins, rng):
    """Puissance par (faisceau, case) : écho pondéré par le faisceau + bruit tiré case par case."""
    S = _bin_peaks(series, n_per_bin, n_bins)
    if sigma2 <= 0:
        return np.abs(g_amp[:, None] * S[None, :]) ** 2
    shape = (len(g_amp), n_bins)
    # bruit : maximum de n_per_bin tirages exponentiels (puissance d'un bruit complexe gaussien)
    u = rng.random(shape)
    noise_max = -np.log1p(-u ** (1.0 / n_per_bin)) * sigma2
    nz = np.sqrt(sigma2 / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    return np.maximum(np.abs(g_amp[:, None] * S[None, :] + nz) ** 2, noise_max)


def normalize(P, n_train, n_guard):
    """Normalisation « CA » le long de la distance : P / moyenne des cellules d'entraînement."""
    k = np.ones(2 * (n_train + n_guard) + 1)
    k[n_train:n_train + 2 * n_guard + 1] = 0.0
    num = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, P)
    cnt = np.convolve(np.ones(P.shape[1]), k, mode="same")[None, :]
    return P / np.maximum(num / np.maximum(cnt, 1), 1e-30)


def ppi_data(res, mode="proc", n_bins=500, bearing_step=1.0, seed=3):
    raw = res["raw"]
    fs, rmax, Tp = raw["fs"], raw["rmax"], raw["Tp"]
    p = res["params"]
    noisy = not res["ideal"]

    n_samples = int(2 * rmax / C_DISPLAY * fs)
    n_per_bin = max(1, n_samples // n_bins)
    n_bins = max(1, min(n_bins, len(raw["y"]) // n_per_bin))
    r_centers = (np.arange(n_bins) + 0.5) * n_per_bin / fs * C_DISPLAY / 2

    bearings = np.arange(0, 360, bearing_step)
    d = (bearings - res["geo"]["bearing"] + 180) % 360 - 180
    gain_db = np.maximum(-3.0 * (d / (p["bw_h"] / 2)) ** 2, -30.0)   # aller
    g_amp = 10 ** (2 * gain_db / 20)                                  # aller-retour, en amplitude
    rng = np.random.default_rng(seed)

    info = {}
    if mode == "raw":
        P = _beams(raw["x_sig"], raw["noise_raw"], g_amp, n_per_bin, n_bins, rng)
        sigma2 = raw["noise_raw"]
        peak = float(np.max(np.abs(raw["x_sig"]) ** 2))
    else:
        P = _beams(raw["y_sig"], raw["noise_mf"], g_amp, n_per_bin, n_bins, rng)
        sigma2 = raw["noise_mf"]
        peak = float(np.max(np.abs(raw["y_sig"]) ** 2))
    info["snr_peak"] = 10 * np.log10(peak / sigma2) if noisy and sigma2 > 0 else None
    info["noise_db"] = 10 * np.log10(sigma2) if sigma2 > 0 else None

    if mode == "proc" and noisy:
        t_bin = n_per_bin / fs
        n_train = max(int(1.0 / t_bin), 8)
        n_guard = max(int((Tp + 0.3) / t_bin) + 1, 2)
        P = normalize(P, n_train, n_guard)
        info.update(n_train=n_train, n_guard=n_guard, t_bin=t_bin, normalized=True,
                    win_train_m=n_train * t_bin * C_DISPLAY / 2, win_guard_m=n_guard * t_bin * C_DISPLAY / 2)
        P_db = 10 * np.log10(np.maximum(P, 1e-3))
        unit = "dB / bruit"
        zr = (-3.0, float(np.clip(np.max(P_db), 15.0, 30.0)))   # fond (≈ 0 dB) visible, écho saturé
    else:
        if not noisy:
            P = P + 10 ** (raw["floor"] / 10)
        P_db = 10 * np.log10(P)
        unit = "dB re 1 µPa"
        if noisy:
            med = float(np.median(P_db))
            zr = (med - 3, max(float(np.max(P_db)), med + 25))
        else:
            zr = (raw["floor"], float(np.max(P_db)))
        info["normalized"] = False
    return dict(bearings=bearings, r=r_centers, P_db=P_db, rmax=float(r_centers[-1]),
                mode=mode, unit=unit, zrange=zr, info=info)


def ppi_image(data, env, ship, npx=400):
    """Rééchantillonne le PPI (faisceau, distance) sur une image cartésienne (est, nord)."""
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
