"""
Signaux : impulsions d'émission, synthèse du signal reçu en bande de base,
filtre adapté, détection CA-CFAR.

Tout est traité en enveloppe complexe (bande de base autour de f0) : on
évite ainsi d'échantillonner la porteuse, seule la bande utile compte.
Les amplitudes sont en µPa (les puissances en µPa²) pour rester cohérent
avec les niveaux en dB re 1 µPa de l'équation du sonar.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve
from scipy.signal.windows import tukey


def make_pulse(kind, Tp, B, fs):
    """Impulsion unitaire (|s| ≈ 1) en bande de base.

    kind : "CW" (fréquence pure) ou "LFM" (modulation linéaire de fréquence, bande B).
    """
    n = max(int(round(Tp * fs)), 2)
    t = (np.arange(n) - n / 2) / fs
    win = tukey(n, 0.08)
    if kind == "LFM":
        s = np.exp(1j * np.pi * (B / Tp) * t**2)
    else:
        s = np.ones(n, dtype=complex)
    return (s * win).astype(complex)


def effective_bandwidth(kind, Tp, B):
    return B if kind == "LFM" else 1.0 / Tp


def synthesize(arrivals, pulse, fs, t_end, noise_power=0.0, seed=0):
    """Signal reçu : somme d'échos retardés (+ bruit blanc complexe gaussien).

    arrivals : liste de (retard s, puissance µPa²)
    """
    rng = np.random.default_rng(seed)
    n = int(t_end * fs) + len(pulse)
    x = np.zeros(n, dtype=complex)
    impulses = np.zeros(n, dtype=complex)
    for tau, p in arrivals:
        k = int(round(tau * fs))
        if 0 <= k < n:
            impulses[k] += np.sqrt(p) * np.exp(1j * rng.uniform(0, 2 * np.pi))
    x += fftconvolve(impulses, pulse)[:n]
    if noise_power > 0:
        x += np.sqrt(noise_power / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return x


def matched_filter(x, pulse):
    """Corrélation avec la réplique, normalisée pour qu'un écho d'amplitude A
    ressorte avec une amplitude A au pic (sortie en µPa équivalents)."""
    h = np.conj(pulse[::-1]) / np.sum(np.abs(pulse) ** 2)
    y = fftconvolve(x, h)
    return y[len(pulse) - 1:len(pulse) - 1 + len(x)]


def ca_cfar(power, n_train=40, n_guard=8, pfa=1e-4):
    """Seuil CA-CFAR (moyenne des cellules d'entraînement de part et d'autre)."""
    N = 2 * n_train
    alpha = N * (pfa ** (-1.0 / N) - 1.0)
    kernel = np.ones(2 * (n_train + n_guard) + 1)
    kernel[n_train:n_train + 2 * n_guard + 1] = 0.0
    # moyenne sur les seules cellules réellement disponibles (bords du signal compris)
    cnt = np.convolve(np.ones_like(power), kernel, mode="same")
    noise = np.convolve(power, kernel, mode="same") / np.maximum(cnt, 1.0)
    return alpha * noise


def peak_decimate(t, v, nmax=4000):
    """Réduit une courbe pour l'affichage en gardant les maxima (crêtes visibles)."""
    n = len(v)
    if n <= nmax:
        return t, v
    k = int(np.ceil(n / nmax))
    m = (n // k) * k
    vv = v[:m].reshape(-1, k)
    idx = np.argmax(vv, axis=1) + np.arange(vv.shape[0]) * k
    return t[idx], v[idx]


def to_db(p, floor=1e-30):
    return 10 * np.log10(np.maximum(p, floor))
