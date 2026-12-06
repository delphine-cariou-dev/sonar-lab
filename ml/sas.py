"""
Image SAS (Synthetic Aperture Sonar, sonar à antenne synthétique) d'une petite zone.

But pédagogique : comparer, sur le même objet, la vignette PPI (distance × relèvement,
celle que voit le classifieur) et l'image qu'on obtiendrait avec un SAS.

Principe du SAS :
  * le porteur avance en ligne droite et regarde sur le côté (sonar latéral) ;
  * il émet un ping tous les D/2 mètres (D = longueur de l'antenne physique) ;
  * on additionne de façon COHÉRENTE (en tenant compte de la phase) les échos de tous les
    pings : c'est comme si l'antenne mesurait toute la longueur parcourue (antenne synthétique).
Résultat : une résolution le long de la route (azimut) de D/2, INDÉPENDANTE de la distance,
au lieu de R·λ/D pour une antenne réelle (≈ 700 m à 4 km pour un faisceau de 10°).

Simulation ici (rétroprojection, *backprojection*) :
  1. pour chaque position du porteur u_k, signal après filtre adapté d_k(r) : un pic de largeur
     c/2B par point brillant, de phase -4πR/λ, pondéré par le diagramme de l'antenne physique,
     plus du bruit complexe de variance 1 ;
  2. chaque pixel (x, ρ) reçoit Σ_k d_k(R_k(x, ρ))·exp(+4πj R_k/λ) : les contributions d'un vrai
     point s'additionnent en phase, celles du bruit non -> gain 10·log10(N pings) ;
  3. image = |Σ w_k ...|² / Σ w_k², en dB au-dessus du niveau moyen du bruit (w_k : fenêtre de Hamming,
     qui baisse les lobes secondaires au prix d'une résolution un peu moins fine).
Hypothèses : trajectoire parfaitement rectiligne et connue (pas d'erreur de navigation),
milieu homogène dans la petite zone, cible immobile pendant l'acquisition.
"""
from __future__ import annotations

import numpy as np

C = 1500.0
HALF = 64.0          # demi-largeur de l'image (m) : 128 m × 128 m
PIX = 1.0            # pixel (m)
N_MAX = 160          # nombre maximal de pings (coût de calcul)


def sas_geometry(f0_hz, r0):
    """Antenne physique D choisie pour garder ~N_MAX pings ; résolution azimut D/2."""
    lam = C / f0_hz
    D = max(2.0, np.sqrt(2 * lam * r0 / N_MAX))     # N = L_sa / (D/2) = 2 λ R / D²
    L_sa = lam * r0 / D                              # longueur d'antenne synthétique
    n = int(np.clip(np.ceil(L_sa / (D / 2)), 16, N_MAX))
    return lam, D, L_sa, n


def sas_image(points_local, r0, f0_hz, pulse, Tp, B, rng, bearing_deg=None, half=HALF):
    """points_local : liste (dr, dx, P) autour du centre (dr le long de la visée, dx en travers, vers la droite
    vu du sonar ; P puissance par ping en unités de bruit). Renvoie (x, y, dB, info).

    Sans bearing_deg : axes du sonar (x = travers, y = distance). Avec bearing_deg (relèvement de la visée) :
    image directement en coordonnées géographiques, x = Est et y = Nord (m), centrées sur l'écho."""
    lam, D, L_sa, n = sas_geometry(f0_hz, r0)
    dres = C * Tp / 2 if pulse == "CW" else C / (2 * B)            # résolution en distance
    u = (np.arange(n) - (n - 1) / 2) * (D / 2)                      # positions du porteur
    x = np.arange(-half, half + PIX / 2, PIX)
    rho = np.arange(-half, half + PIX / 2, PIX)
    X, RHO = np.meshgrid(x, rho)
    if bearing_deg is not None:                       # grille Est/Nord -> coordonnées du sonar
        b = np.radians(bearing_deg)
        E, N = X, RHO
        RHO = E * np.sin(b) + N * np.cos(b)           # le long de la visée
        X = E * np.cos(b) - N * np.sin(b)             # en travers (vers la droite vu du sonar)
    # cases de distance fines pour le signal de chaque ping
    reach = half * 1.42 + 40                          # coins de l'image (grille tournée en Est/Nord)
    rb = np.arange(-reach, reach, min(0.25, dres / 3))
    pts = np.asarray([p for p in points_local if abs(p[0]) < reach and abs(p[1]) < reach], dtype=float)
    acc = np.zeros(X.shape, dtype=complex)
    win = np.hamming(n)                                          # pondération : lobes secondaires plus bas
    for uk, wk in zip(u, win):
        d = (rng.standard_normal(rb.size) + 1j * rng.standard_normal(rb.size)) / np.sqrt(2)
        if len(pts):
            Rs = np.hypot(r0 + pts[:, 0], pts[:, 1] - uk)
            theta = (pts[:, 1] - uk) / Rs
            amp = np.sqrt(pts[:, 2]) * np.sinc(D * theta / lam)    # diagramme de l'antenne physique
            env = np.sinc((rb[:, None] - (Rs - r0)[None, :]) / dres) ** 2   # compression pondérée (lobes -26 dB)
            d = d + env @ (amp * np.exp(-4j * np.pi * Rs / lam))
        Rp = np.hypot(r0 + RHO, X - uk)
        v = np.interp(Rp - r0, rb, d.real) + 1j * np.interp(Rp - r0, rb, d.imag)
        acc += wk * v * np.exp(4j * np.pi * Rp / lam)
    img = np.abs(acc) ** 2 / np.sum(win ** 2)                   # bruit seul : niveau moyen 1 (0 dB)
    info = dict(D=D, L_sa=L_sa, n=n, res_az=D / 2, res_r=dres, lam=lam,
                res_az_real=r0 * lam / D)
    return x, rho, 10 * np.log10(np.maximum(img, 1e-6)), info
