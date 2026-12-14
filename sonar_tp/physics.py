"""
Formules d'acoustique sous-marine utilisées dans le TP.

Conventions : profondeur z en mètres (positive vers le bas), T en °C,
S en psu, fréquences en Hz sauf mention contraire, niveaux en dB.
"""
from __future__ import annotations

import numpy as np

LOG10E = np.log10(np.e)


# ---------------------------------------------------------------------------
# Célérité
# ---------------------------------------------------------------------------
def sound_speed_mackenzie(T, S, z):
    """Célérité du son (m/s) - équation de Mackenzie (1981).

    Validité : 2-30 °C, 25-40 psu, 0-8000 m. Erreur type ~0.07 m/s.
    """
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    z = np.asarray(z, dtype=float)
    return (1448.96 + 4.591 * T - 5.304e-2 * T**2 + 2.374e-4 * T**3
            + 1.340 * (S - 35.0) + 1.630e-2 * z + 1.675e-7 * z**2
            - 1.025e-2 * T * (S - 35.0) - 7.139e-13 * T * z**3)


def sound_speed_sensitivities(T, S, z):
    """Dérivées partielles de c : (dc/dT [m/s/°C], dc/dS [m/s/psu], dc/dz [m/s/m])."""
    h = 1e-3
    dT = (sound_speed_mackenzie(T + h, S, z) - sound_speed_mackenzie(T - h, S, z)) / (2 * h)
    dS = (sound_speed_mackenzie(T, S + h, z) - sound_speed_mackenzie(T, S - h, z)) / (2 * h)
    dz = (sound_speed_mackenzie(T, S, z + 1.0) - sound_speed_mackenzie(T, S, z - 1.0)) / 2.0
    return float(dT), float(dS), float(dz)


# ---------------------------------------------------------------------------
# Absorption
# ---------------------------------------------------------------------------
def absorption_francois_garrison(f_hz, T, S, z, pH=8.0):
    """Coefficient d'absorption (dB/km) - Francois & Garrison (1982).

    Somme des relaxations acide borique + sulfate de magnésium + viscosité pure.
    """
    f = np.asarray(f_hz, dtype=float) / 1000.0  # kHz
    T = np.asarray(T, dtype=float)
    S = np.asarray(S, dtype=float)
    z = np.asarray(z, dtype=float)
    c = 1412.0 + 3.21 * T + 1.19 * S + 0.0167 * z
    theta = 273.0 + T

    # Acide borique
    A1 = 8.86 / c * 10 ** (0.78 * pH - 5.0)
    P1 = 1.0
    f1 = 2.8 * np.sqrt(S / 35.0) * 10 ** (4.0 - 1245.0 / theta)
    # Sulfate de magnésium
    A2 = 21.44 * S / c * (1.0 + 0.025 * T)
    P2 = 1.0 - 1.37e-4 * z + 6.2e-9 * z**2
    f2 = 8.17 * 10 ** (8.0 - 1990.0 / theta) / (1.0 + 0.0018 * (S - 35.0))
    # Eau pure
    P3 = 1.0 - 3.83e-5 * z + 4.9e-10 * z**2
    A3 = np.where(
        T <= 20.0,
        4.937e-4 - 2.59e-5 * T + 9.11e-7 * T**2 - 1.50e-8 * T**3,
        3.964e-4 - 1.146e-5 * T + 1.45e-7 * T**2 - 6.5e-10 * T**3,
    )
    return (A1 * P1 * f1 * f**2 / (f1**2 + f**2)
            + A2 * P2 * f2 * f**2 / (f2**2 + f**2)
            + A3 * P3 * f**2)


# ---------------------------------------------------------------------------
# Houle, vent, bruit ambiant
# ---------------------------------------------------------------------------
def wind_from_hs(hs):
    """Vitesse du vent (m/s) d'une mer pleinement développée (Pierson-Moskowitz).

    Hs ≈ 0.21 U² / g  →  U = sqrt(g Hs / 0.21)
    """
    return np.sqrt(9.81 * np.maximum(hs, 0.0) / 0.21)


def wenz_noise_db(f_hz, wind_ms, shipping=0.5):
    """Densité spectrale du bruit ambiant (dB re 1 µPa²/Hz) - courbes de Wenz
    sous la forme paramétrique de Coates (1990).

    shipping : activité du trafic maritime entre 0 (faible) et 1 (fort).
    Retourne aussi le détail des composantes.
    """
    f = np.maximum(np.asarray(f_hz, dtype=float) / 1000.0, 1e-4)  # kHz
    w = np.maximum(wind_ms, 0.0)
    comps = {
        "turbulence": 17.0 - 30.0 * np.log10(f),
        "trafic": 40.0 + 20.0 * (shipping - 0.5) + 26.0 * np.log10(f) - 60.0 * np.log10(f + 0.03),
        "vent / houle": 50.0 + 7.5 * np.sqrt(w) + 20.0 * np.log10(f) - 40.0 * np.log10(f + 0.4),
        "thermique": -15.0 + 20.0 * np.log10(f),
    }
    total = 10 * np.log10(sum(10 ** (v / 10.0) for v in comps.values()))
    return total, comps


# ---------------------------------------------------------------------------
# Interfaces
# ---------------------------------------------------------------------------
def surface_reflection_intensity(theta_g, f_hz, c, hs, eta=0.5):
    """Coefficient de réflexion en intensité de la surface agitée.

    Modèle de Kirchhoff/Eckart pour la partie cohérente :
        |R|² = exp(-4 k² σ² sin²θ),  σ = Hs/4 (écart-type d'élévation)
    Une fraction `eta` de l'énergie diffusée de façon incohérente est
    supposée rester dans le guide (diffusion vers l'avant), le reste est perdu.
    """
    k = 2 * np.pi * f_hz / c
    sigma = np.maximum(hs, 0.0) / 4.0
    coh = np.exp(-4.0 * (k * sigma * np.sin(theta_g)) ** 2)
    return coh + eta * (1.0 - coh)


def rayleigh_parameter(theta_g, f_hz, c, hs):
    """Paramètre de Rayleigh  P = 2 k σ sinθ  (P<1 : surface « lisse »)."""
    return 2 * (2 * np.pi * f_hz / c) * (hs / 4.0) * np.sin(theta_g)


SEDIMENTS = {
    # c (m/s), rho (g/cm3), atténuation (dB/λ), constante de Lambert mu (dB)
    "vase": dict(label="Vase", c=1520.0, rho=1.45, att=0.15, mu=-35.0),
    "sable": dict(label="Sable", c=1700.0, rho=1.95, att=0.80, mu=-27.0),
    "gravier": dict(label="Gravier", c=1800.0, rho=2.05, att=0.90, mu=-22.0),
    "roche": dict(label="Roche", c=2400.0, rho=2.50, att=0.20, mu=-17.0),
}


def bottom_reflection_intensity(theta_g, c_water, sediment="sable", rho_w=1.03):
    """|R|² d'une interface fluide/fluide (Rayleigh) avec atténuation du sédiment."""
    sed = SEDIMENTS[sediment]
    delta = sed["att"] / (40 * np.pi * LOG10E)  # dB/λ -> partie imaginaire relative
    c2 = sed["c"] / (1 + 1j * delta)
    n = c_water / c2
    m = sed["rho"] / rho_w
    s1 = np.sin(theta_g)
    cos1 = np.cos(theta_g)
    root = np.sqrt(n**2 - cos1**2 + 0j)
    R = (m * s1 - root) / (m * s1 + root)
    return np.abs(R) ** 2


def bottom_scattering_strength(theta_g, sediment="sable"):
    """Indice de rétrodiffusion du fond (dB) - loi de Lambert : μ + 10 log sin²θ."""
    mu = SEDIMENTS[sediment]["mu"]
    return mu + 10 * np.log10(np.maximum(np.sin(theta_g), 1e-3) ** 2)


def surface_scattering_strength(theta_g, wind_ms, f_hz):
    """Indice de rétrodiffusion de surface (dB) - Chapman & Harris (1962)."""
    w_kn = np.maximum(wind_ms * 1.9438, 0.5)
    theta_deg = np.clip(np.degrees(theta_g), 0.5, 90.0)
    beta = 107.0 * (w_kn * f_hz ** (1.0 / 3.0)) ** (-0.58)
    ss = 3.3 * beta * np.log10(theta_deg / 30.0) - 42.4 * np.log10(beta) + 2.6
    return np.minimum(ss, -5.0)


# ---------------------------------------------------------------------------
# Antenne & détection
# ---------------------------------------------------------------------------
def directivity_index(bw_h_deg, bw_v_deg):
    """Indice de directivité approché (dB) d'une antenne d'ouvertures données."""
    return 10 * np.log10(41253.0 / (max(bw_h_deg, 1.0) * max(bw_v_deg, 1.0)))


def beam_pattern_power(theta_deg, tilt_deg, bw_deg, floor_db=-30.0):
    """Diagramme vertical en puissance (gaussien, -3 dB à ±bw/2, plancher de lobes secondaires)."""
    x = (np.asarray(theta_deg) - tilt_deg) / (bw_deg / 2.0)
    db = np.maximum(-3.0 * x**2, floor_db)
    return 10 ** (db / 10.0)


def albersheim_snr_db(pd=0.5, pfa=1e-4, n=1):
    """SNR requis (dB) - formule d'Albersheim (cible non fluctuante, détection d'enveloppe)."""
    A = np.log(0.62 / pfa)
    B = np.log(pd / (1 - pd))
    return -5 * np.log10(n) + (6.2 + 4.54 / np.sqrt(n + 0.44)) * np.log10(A + 0.12 * A * B + 1.7 * B)

