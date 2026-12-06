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

Profondeur (SAS interférométrique) : deux récepteurs l'un au-dessus de l'autre, écartés de D_V.
Un écho arrivant avec l'angle vertical θ (vers le bas) atteint le récepteur du bas avec un
déphasage Δφ = 2π·D_V·sin θ / λ. Sur les deux images SAS, la phase de I1·conj(I2) donne Δφ,
donc θ, donc la profondeur : z = z_sonar + R·tan θ (trajet en ligne droite, sans réfraction).
Un écho qui a rebondi sur la surface ou le fond arrive avec l'angle de son « image » : sa
profondeur apparente est fausse (au-dessus de la surface ou sous le fond), ce qui le trahit.
"""
from __future__ import annotations

import numpy as np

C = 1500.0
HALF = 64.0          # demi-largeur de l'image (m) : 128 m × 128 m
PIX = 1.0            # pixel (m)
N_MAX = 160          # nombre maximal de pings (coût de calcul)
D_V = 0.1            # écart vertical entre les deux récepteurs (m) : < λ/2 jusqu'à 7 kHz, donc aucune ambiguïté de phase


def sas_geometry(f0_hz, r0):
    """Antenne physique D choisie pour garder ~N_MAX pings ; résolution azimut D/2."""
    lam = C / f0_hz
    D = max(2.0, np.sqrt(2 * lam * r0 / N_MAX))     # N = L_sa / (D/2) = 2 λ R / D²
    L_sa = lam * r0 / D                              # longueur d'antenne synthétique
    n = int(np.clip(np.ceil(L_sa / (D / 2)), 16, N_MAX))
    return lam, D, L_sa, n


def sas_image(points_local, r0, f0_hz, pulse, Tp, B, rng, bearing_deg=None, half=HALF, noise=True,
              interfero=False, z_sonar=7.0, record_raw=False):
    # info["db_clean"] : la même image sans bruit (signal seul), calculée dans la même boucle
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
    pts = np.asarray([tuple(p) + (0.0,) * (4 - len(p)) for p in points_local
                      if abs(p[0]) < reach and abs(p[1]) < reach], dtype=float).reshape(-1, 4)
    X, RHO = X.astype(np.float32), RHO.astype(np.float32)        # simple précision : 2× plus rapide
    acc_2 = np.zeros(X.shape, dtype=np.complex64)    # récepteur du bas (signal + bruit), pour l'interférométrie
    acc_s = np.zeros(X.shape, dtype=np.complex64)    # signal seul
    acc_n = np.zeros(X.shape, dtype=np.complex64)    # bruit seul (les deux s'additionnent : traitement linéaire)
    win = np.hamming(n)                                          # pondération : lobes secondaires plus bas
    raw = []                                         # données brutes : |signal + bruit|² de chaque ping
    step = max(1, int(round(1.0 / (rb[1] - rb[0]))))   # (une case par mètre pour l'affichage)
    for uk, wk in zip(u, win):
        Rp = np.hypot(np.float32(r0) + RHO, X - np.float32(uk))
        # phase calculée sur l'écart à r0 (petit nombre) : la simple précision reste exacte
        ph = (wk * np.exp(1j * (4 * np.pi * r0 / lam % (2 * np.pi)))) * np.exp(
            np.complex64(4j * np.pi / lam) * (Rp - np.float32(r0)))
        def bp(d):
            return ph * (np.interp(Rp - r0, rb, d.real) + 1j * np.interp(Rp - r0, rb, d.imag))
        dn = np.zeros(rb.size, dtype=complex)
        if noise:
            dn = (rng.standard_normal(rb.size) + 1j * rng.standard_normal(rb.size)) / np.sqrt(2)
            acc_n += bp(dn)
            if interfero:
                acc_2 += bp((rng.standard_normal(rb.size) + 1j * rng.standard_normal(rb.size)) / np.sqrt(2))
        if len(pts):
            Rs = np.hypot(r0 + pts[:, 0], pts[:, 1] - uk)
            theta = (pts[:, 1] - uk) / Rs
            amp = np.sqrt(pts[:, 2]) * np.sinc(D * theta / lam)    # diagramme de l'antenne physique
            env = np.sinc((rb[:, None] - (Rs - r0)[None, :]) / dres) ** 2   # compression pondérée (lobes -26 dB)
            cplx = amp * np.exp(-4j * np.pi * (Rs - r0) / lam) * np.exp(-1j * (4 * np.pi * r0 / lam % (2 * np.pi)))
            ds = env @ cplx
            acc_s += bp(ds)
            if record_raw:
                raw.append(np.abs(ds + dn)[::step] ** 2)
            if interfero:                                         # récepteur du bas : déphasage selon l'angle vertical
                acc_2 += bp(env @ (cplx * np.exp(2j * np.pi * D_V * np.sin(pts[:, 3]) / lam)))
    norm = np.sum(win ** 2)                                      # bruit seul : niveau moyen 1 (0 dB)
    img = np.abs(acc_s + acc_n) ** 2 / norm
    img_clean = np.abs(acc_s) ** 2 / norm
    depth = None
    if interfero:                                                # carte de profondeur, pixel par pixel
        dphi = np.angle((acc_s + acc_n) * np.conj(acc_2))
        dphi = -dphi                                             # convention : récepteur du bas en avance
        sin_t = np.clip(dphi * lam / (2 * np.pi * D_V), -0.99, 0.99)
        depth = z_sonar + (r0 + RHO) * np.tan(np.arcsin(sin_t))
    if record_raw and not raw:
        raw = [np.ones(rb[::step].size)] * n
    info = dict(D=D, L_sa=L_sa, n=n, res_az=D / 2, res_r=dres, lam=lam,
                res_az_real=r0 * lam / D, db_clean=10 * np.log10(np.maximum(img_clean, 1e-6)), depth=depth)
    if record_raw:                                   # pings bruts : distance × position du porteur
        info.update(raw_db=10 * np.log10(np.maximum(np.array(raw), 1e-6)), raw_r=rb[::step], raw_u=u)
    return x, rho, 10 * np.log10(np.maximum(img, 1e-6)), info


# ---------------------------------------------------------------------------
# SAS « rapide » pour l'apprentissage : image d'une antenne synthétique parfaitement focalisée
# ---------------------------------------------------------------------------
# Pour des points brillants, l'image focalisée est la somme des réponses impulsionnelles (PSF) :
# un pic de largeur res_r en distance et D/2 le long de la route, avec la phase de chaque point.
# C'est ce que donne la rétroprojection ci-dessus (à la pondération près), en mille fois plus rapide :
# indispensable pour fabriquer des dizaines de milliers de vignettes.
SAS_N, SAS_PIX = 64, 2.0          # vignette SAS : 64 × 64 pixels de 2 m (128 m × 128 m)


def depth_from_pair(I1, I2, lam, r, z_sonar, frac_db=6.0):
    """Profondeur estimée d'un écho : phase de Σ I1·conj(I2) sur les pixels à moins de frac_db du maximum."""
    p = np.abs(I1) ** 2
    i, j = np.unravel_index(np.argmax(p), p.shape)              # autour du pixel le plus fort seulement :
    win = np.zeros_like(p, dtype=bool)                          # une copie multitrajet plus loin a un autre angle
    win[max(i - 4, 0):i + 5, max(j - 4, 0):j + 5] = True
    m = win & (p >= p.max() * 10 ** (-frac_db / 10))
    dphi = -np.angle(np.sum(I1[m] * np.conj(I2[m])))
    sin_t = np.clip(dphi * lam / (2 * np.pi * D_V), -0.99, 0.99)
    return float(z_sonar + r * np.tan(np.arcsin(sin_t)))


def sas_fast(points_local, r0, f0_hz, pulse, Tp, B, rng, z_sonar=7.0, bw_h_deg=10.0, z_bottom=1e4):
    """Vignette SAS (dB au-dessus du bruit, [SAS_N distance, SAS_N travers]) + profondeur estimée.

    points_local : (dr, dx, P par ping en unités de bruit, angle vertical rad).
    Recherche du pic : l'écho n'est localisé par le PPI qu'à un faisceau près en travers ; on calcule donc
    une bande SAS sur toute la largeur du faisceau, on repère l'objet le plus fort et on recadre dessus."""
    lam, D, L_sa, n = sas_geometry(f0_hz, r0)
    gain = 0.73 * n                                   # gain cohérent des n pings (fenêtre de Hamming)
    res_r = max(C * Tp / 2 if pulse == "CW" else C / (2 * B), SAS_PIX / 2)
    res_x = max(D / 2, SAS_PIX / 2)
    half_x = min(r0 * np.tan(np.radians(bw_h_deg / 2)), 600.0)
    rows = (np.arange(SAS_N) - SAS_N / 2 + 0.5) * SAS_PIX
    cols = np.arange(-half_x, half_x + SAS_PIX / 2, SAS_PIX)
    pts = np.asarray([tuple(p) + (0.0,) * (4 - len(p)) for p in points_local
                      if abs(p[0]) < SAS_N * SAS_PIX and abs(p[1]) < half_x + 50], dtype=float).reshape(-1, 4)
    shape = (rows.size, cols.size)
    I1 = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
    if len(pts):
        a = np.sqrt(pts[:, 2] * gain) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(pts)))
        Pr = np.sinc((rows[:, None] - pts[None, :, 0]) / res_r) ** 2          # [rows, pts]
        Px = np.sinc((cols[:, None] - pts[None, :, 1]) / res_x) ** 2          # [cols, pts]
        I1 = I1 + (Pr * a) @ Px.T
    # recadrage sur l'objet le plus fort (énergie lissée sur 20 m en travers)
    e = np.convolve((np.abs(I1) ** 2).sum(0), np.ones(10), mode="same")
    c0 = int(np.clip(np.argmax(e), SAS_N // 2, cols.size - SAS_N // 2))
    sl = slice(c0 - SAS_N // 2, c0 + SAS_N // 2)
    J1 = I1[:, sl]
    db = 10 * np.log10(np.maximum(np.abs(J1) ** 2, 1e-6))
    i, j = np.unravel_index(np.argmax(db), db.shape)
    est = array_depth(points_local, float(rows[i]), float(cols[sl][j]), r0, lam, res_r, res_x, z_sonar,
                      z_bottom, gain, rng, pix=SAS_PIX)
    return db, est["z_est"], dict(res_r=res_r, res_x=res_x, gain_db=10 * np.log10(gain), x_center=float(cols[c0]),
                                  array=est)


SAS_DB_LO, SAS_DB_HI = -5.0, 75.0


def sas_to_unit(db):
    return np.clip((db - SAS_DB_LO) / (SAS_DB_HI - SAS_DB_LO), 0, 1).astype(np.float16)


def depth_features(z_est, z_bottom):
    """Entrées « profondeur » du réseau : profondeur estimée, profondeur du fond, hauteur au-dessus du fond."""
    return np.array([np.clip(z_est / 1000.0, -1, 5), z_bottom / 1000.0,
                     np.clip((z_bottom - z_est) / 100.0, -5, 10)], dtype=np.float32)


# ---------------------------------------------------------------------------
# Profondeur par antenne verticale (formation de voies en site)
# ---------------------------------------------------------------------------
# Deux récepteurs ne mesurent qu'UN angle : si l'écho direct et son reflet en surface arrivent en même
# temps (miroir de Lloyd, très fréquent à longue distance), ils mesurent un angle moyen et la profondeur
# est fausse. Une antenne verticale de M hydrophones (pas λ/2, hauteur ≈ ARRAY_H) forme des voies en site :
# elle balaie l'angle θ et voit un pic par trajet. On garde le pic dont la profondeur est DANS l'eau.
ARRAY_H = 6.0                      # hauteur de l'antenne verticale (m) : résolution en site ≈ λ / ARRAY_H


def array_geometry(lam):
    d = lam / 2
    m = int(np.clip(np.ceil(ARRAY_H / d), 4, 64))
    return d, m


def array_depth(points_local, rho0, x0, r0, lam, res_r, res_x, z_sonar, z_bottom, gain, rng, half_win=4,
                pix=1.0):
    """Profondeur d'un écho centré en (rho0, x0) par formation de voies en site.

    Renvoie dict(z_est, theta_deg, peaks=[(θ°, z, niveau dB)], scan=(θ°, P dB), direct=bool)."""
    d, m = array_geometry(lam)
    k = 2 * np.pi / lam
    pts = np.asarray([tuple(p) + (0.0,) * (4 - len(p)) for p in points_local], dtype=float).reshape(-1, 4)
    rr = rho0 + np.arange(-half_win, half_win + 1) * pix
    xx = x0 + np.arange(-half_win, half_win + 1) * pix
    npx = rr.size * xx.size
    X = (rng.standard_normal((npx, m)) + 1j * rng.standard_normal((npx, m))) / np.sqrt(2)
    if len(pts):
        sel = (np.abs(pts[:, 0] - rho0) < 6 * res_r + 10) & (np.abs(pts[:, 1] - x0) < 6 * res_x + 10)
        q = pts[sel]
        if len(q):
            a = np.sqrt(q[:, 2] * gain) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(q)))
            W = (np.sinc((rr[:, None] - q[None, :, 0]) / res_r) ** 2)[:, None, :] * \
                (np.sinc((xx[:, None] - q[None, :, 1]) / res_x) ** 2)[None, :, :]       # [nr, nx, pts]
            steer = np.exp(1j * k * d * np.arange(m)[None, :] * np.sin(q[:, 3])[:, None])  # [pts, m]
            X = X + W.reshape(npx, -1) @ (a[:, None] * steer)
    w = np.sum(np.abs(X) ** 2, 1)
    X = X[w >= w.max() * 0.25]                       # pixels de l'écho (à moins de 6 dB du plus fort)
    Rm = X.T @ X.conj() / len(X)                      # matrice de covariance spatiale E[x xᴴ] [m, m]
    th = np.radians(np.arange(-60.0, 60.0001, 0.05))
    A = np.exp(1j * k * d * np.arange(m)[:, None] * np.sin(th)[None, :])
    P = np.real(np.sum(A.conj() * (Rm @ A), 0)) / m ** 2         # Bartlett : aᴴ(θ) R a(θ)
    Pdb = 10 * np.log10(np.maximum(P, 1e-12))
    loc = np.nonzero((Pdb[1:-1] > Pdb[:-2]) & (Pdb[1:-1] >= Pdb[2:]) & (Pdb[1:-1] > Pdb.max() - 10))[0] + 1
    if not len(loc):
        loc = np.array([int(np.argmax(Pdb))])
    peaks = sorted([(float(np.degrees(th[i])), float(z_sonar + r0 * np.tan(th[i])), float(Pdb[i])) for i in loc],
                   key=lambda t: -t[2])
    inside = [p for p in peaks if -5.0 <= p[1] <= z_bottom + 5.0]
    best = inside[0] if inside else peaks[0]
    return dict(z_est=best[1], theta_deg=best[0], peaks=peaks, direct=bool(inside),
                scan=(np.degrees(th), Pdb - Pdb.max()), m=m, d=d)
