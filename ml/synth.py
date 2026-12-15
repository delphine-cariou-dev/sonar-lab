"""
Synthèse d'images PPI étiquetées pour l'apprentissage.

Une « scène » = un vrai ping simulé (sonar_tp.simulation.run_ping) : profil de
célérité, tracé de rayons, pertes TL(r, z), temps de trajet T(r, z), bruit
après filtre adapté, et arrivées multitrajets de l'écho du sous-marin.

À partir d'une scène, on fabrique plusieurs images (avec / sans sous-marin),
chacune avec ses fausses cibles et son propre tirage de bruit :

  * image polaire  [relèvement × distance] = [N_BRG × N_RNG] ;
  * chaque cible = ensemble de points brillants (amplitude complexe, phase
    aléatoire) vus par chaque faisceau avec le gain aller-retour du diagramme
    horizontal, et étalés en distance par la réponse du filtre adapté ;
  * bruit : maximum du bruit sur la case distance (comme l'écran PPI) ;
  * normalisation CA en distance -> RSB local en dB (image « traitée »).

Fausses cibles (même grille TL / temps, hypothèse d'un milieu homogène en
azimut) :
  * épave   : posée sur le fond, 2-3 points brillants sur 20-60 m, TS 5-20 dB ;
  * banc de poissons : nuage de 20-40 diffuseurs sur 80-300 m, TS total -10..+12 dB.
Le sous-marin : 3 points brillants (avant, kiosque, arrière) répartis sur
L·|cos(aspect)| en distance, et ses vraies arrivées multitrajets.

Difficulté contrôlée : chaque objet (vrai ou faux) est atténué au hasard pour
que son RSB après filtre adapté (par échantillon) tombe dans la même plage,
16..36 dB, pour le sous-marin et pour les leurres (à l'écran, le bruit affiché
est le maximum de chaque case : ~7 dB au-dessus du bruit moyen). Physiquement : plus loin, émission
plus faible ou aspect défavorable. La luminosité ne suffit donc plus à
distinguer un sous-marin d'un leurre : il faut la forme et les multitrajets.
"""
from __future__ import annotations

import numpy as np

C_DISPLAY = 1500.0
N_BRG = 128          # cases en relèvement (2,8125° chacune)
N_RNG = 128          # cases en distance
R_IMG = 8000.0       # m, portée de l'image
DB_MIN, DB_MAX = -5.0, 35.0   # dynamique (dB au-dessus du bruit local) avant mise à l'échelle


def _beam_amp(brg_bins_deg, phi, bw_h):
    d = (brg_bins_deg - phi + 180.0) % 360.0 - 180.0
    gain_db = np.maximum(-3.0 * (d / (bw_h / 2.0)) ** 2, -30.0)
    return 10 ** (2 * gain_db / 20.0)               # aller-retour, en amplitude


def _range_kernel(r_app, r_edges, half_width):
    """Amplitude du filtre adapté dans chaque case : valeur au point de la case le plus proche."""
    lo, hi = r_edges[:-1], r_edges[1:]
    d = np.where(r_app < lo, lo - r_app, np.where(r_app > hi, r_app - hi, 0.0))
    return np.clip(1.0 - d / max(half_width, 1e-3), 0.0, 1.0)


def sub_visibility(res, noise_mf):
    """(RSB physique total de l'écho du sous-marin en dB, distance apparente de l'arrivée principale)."""
    if not res["arrivals"]:
        return -np.inf, np.inf
    P = sum(10 ** (a["level"] / 10.0) for a in res["arrivals"])
    a0 = max(res["arrivals"], key=lambda a: a["level"])
    return 10 * np.log10(P / noise_mf), C_DISPLAY * a0["t"] / 2.0


class Scene:
    """Encapsule un ping : de quoi placer n'importe quelle cible dans la coupe."""

    def __init__(self, res, sub, rng):
        self.res, self.sub, self.rng = res, sub, rng
        g = res["grid"]
        self.r, self.z = g["r"], g["z"]
        self.tl = np.where(np.isfinite(g["tl"]), g["tl"], 200.0)
        tt = g["tt"]
        self.tt = np.where(np.isfinite(tt), tt, np.nan)
        self.zb_r = res["section"]["r"]
        self.zb = res["section"]["zb"]
        p = res["params"]
        self.SL = p["SL"]
        self.bw_h = p["bw_h"]
        self.half_width = (C_DISPLAY * p["Tp"] / 2.0) if p["pulse"] == "CW" else C_DISPLAY / (2.0 * p["B"])
        raw = res["raw"]
        self.fs = raw["fs"]
        self.noise_mf = raw["noise_mf"]
        if not self.noise_mf or self.noise_mf <= 0:
            # Ping lancé sans « Bruit ambiant » : l'image est normalisée par le bruit local, il en faut un.
            # On prend le bruit ambiant réel à cet endroit (Wenz, vent issu de Hs), comme à l'entraînement.
            b = res["budget"]
            noise_raw = 10 ** ((b["NL_spec"] + 10 * np.log10(self.fs) - b["DI"]) / 10.0)
            self.noise_mf = noise_raw / max(res["method"]["n_pulse"], 1)
            self.noise_added = True
        else:
            self.noise_added = False
        self.Tp = p["Tp"]
        self.brg_sub = res["geo"]["bearing"]

    def echo_at(self, r, z, ts_db):
        """(distance apparente, puissance) d'un diffuseur à (r, z), trajet moyen de la grille."""
        j = int(np.clip(np.searchsorted(self.r, r), 0, len(self.r) - 1))
        i = int(np.clip(np.searchsorted(self.z, z), 0, len(self.z) - 1))
        tl = self.tl[i, j]
        t = self.tt[i, j]
        if not np.isfinite(t):
            t = r / C_DISPLAY
        return C_DISPLAY * t, 10 ** ((self.SL - 2 * tl + ts_db) / 10.0)

    def bottom_at(self, r):
        return float(np.interp(r, self.zb_r, self.zb))


def _sub_scatterers(scene, rng, ts_jitter_db):
    """Points brillants du sous-marin : chaque arrivée multitrajet × 3 points le long de la coque."""
    res = scene.res
    aspect = np.radians(res["geo"]["aspect"])
    extent = 100.0 * abs(np.cos(aspect))            # étalement en distance de la coque
    frac = np.array([0.3, 0.4, 0.3])
    offs = np.array([-0.5, 0.0, 0.5]) * extent
    out = []
    g = 10 ** (ts_jitter_db / 10.0)
    for a in res["arrivals"]:
        P = 10 ** (a["level"] / 10.0) * g
        r_app = C_DISPLAY * a["t"] / 2.0
        for f, o in zip(frac, offs):
            out.append((scene.brg_sub, r_app + o, P * f))
    return out


def _wreck(scene, rng):
    brg = rng.uniform(0, 360)
    r = rng.uniform(800, R_IMG - 300)
    z = scene.bottom_at(r) - 3.0
    ts = rng.uniform(5, 20)
    n = rng.integers(2, 4)
    length = rng.uniform(20, 60)
    r_app, P = scene.echo_at(r, z, ts)
    w = rng.dirichlet(np.ones(n))
    return [(brg, r_app + rng.uniform(-0.5, 0.5) * length, P * wi) for wi in w], dict(kind="épave", brg=brg, r=r_app)


def _school(scene, rng):
    brg0 = rng.uniform(0, 360)
    r0 = rng.uniform(600, R_IMG - 400)
    z = rng.uniform(15, min(200, scene.bottom_at(r0) - 10))
    ts_tot = rng.uniform(-10, 12)
    n = int(rng.integers(20, 41))
    size_r = rng.uniform(80, 300)
    size_x = rng.uniform(80, 300)
    r_app, P = scene.echo_at(r0, z, ts_tot)
    pts = []
    for _ in range(n):
        dr = rng.normal(0, size_r / 4)
        dx = rng.normal(0, size_x / 4)
        dbrg = np.degrees(dx / max(r0, 1.0))
        pts.append((brg0 + dbrg, r_app + dr, P / n * rng.exponential(1.0)))
    return pts, dict(kind="banc", brg=brg0, r=r_app)


def render(scene, scatterers, rng):
    """Image traitée (RSB local en dB) [N_BRG, N_RNG] + carte brute de puissance."""
    brg_bins = (np.arange(N_BRG) + 0.5) * 360.0 / N_BRG
    r_edges = np.linspace(0.0, R_IMG, N_RNG + 1)
    S = np.zeros((N_BRG, N_RNG), dtype=complex)
    for brg, r_app, P in scatterers:
        if r_app <= 0 or r_app >= R_IMG + scene.half_width:
            continue
        amp = np.sqrt(P) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        S += np.outer(_beam_amp(brg_bins, brg, scene.bw_h), _range_kernel(r_app, r_edges, scene.half_width) * amp)

    sigma2 = scene.noise_mf
    t_bin = 2 * (R_IMG / N_RNG) / C_DISPLAY
    k = max(1, int(round(t_bin * scene.fs)))
    u = rng.random(S.shape)
    noise_max = -np.log1p(-u ** (1.0 / k)) * sigma2
    nz = np.sqrt(sigma2 / 2) * (rng.standard_normal(S.shape) + 1j * rng.standard_normal(S.shape))
    P = np.maximum(np.abs(S + nz) ** 2, noise_max)

    # normalisation CA le long de la distance (même principe que l'écran PPI traité)
    n_train = max(int(1.0 / t_bin), 6)
    n_guard = max(int((scene.Tp + 0.3) / t_bin) + 1, 2)
    ker = np.ones(2 * (n_train + n_guard) + 1)
    ker[n_train:n_train + 2 * n_guard + 1] = 0.0
    num = np.apply_along_axis(lambda v: np.convolve(v, ker, mode="same"), 1, P)
    cnt = np.convolve(np.ones(N_RNG), ker, mode="same")[None, :]
    snr_db = 10 * np.log10(P / np.maximum(num / np.maximum(cnt, 1), 1e-30))
    return snr_db.astype(np.float32)


def _attenuate(pts, noise, rng, snr_range):
    """Ramène le RSB total d'un objet dans snr_range (atténuation seulement, jamais d'amplification)."""
    if not pts:
        return pts, np.nan, np.nan
    tot = sum(q[2] for q in pts)
    snr_phys = 10 * np.log10(tot / noise)
    target = rng.uniform(*snr_range)
    f = 10 ** (min(target - snr_phys, 0.0) / 10.0)
    return [(b, r, P * f) for b, r, P in pts], snr_phys, snr_phys + 10 * np.log10(f)


def make_images(scene, n_images, rng, p_sub=0.5, max_wrecks=2, max_schools=2,
                snr_sub=(16.0, 36.0), snr_false=(16.0, 36.0)):
    """Fabrique n_images à partir d'une scène. Retourne (X, labels, infos)."""
    X, labels = [], []
    r_edges = np.linspace(0.0, R_IMG, N_RNG + 1)
    for _ in range(n_images):
        present = rng.random() < p_sub
        scat, objs = [], []
        sub_info = dict(brg_bin=-1, rng_bin=-1, snr_peak_db=np.nan)
        sub_info["snr_phys_db"] = np.nan
        if present:
            pts = _sub_scatterers(scene, rng, rng.normal(0.0, 2.0))
            pts, snr_phys, snr = _attenuate(pts, scene.noise_mf, rng, snr_sub)
            scat += pts
            if pts:
                # case du point brillant le plus fort (pour la localisation)
                b, r, P = max(pts, key=lambda q: q[2])
                sub_info = dict(brg_bin=int((b % 360) / (360.0 / N_BRG)),
                                rng_bin=int(np.clip(np.searchsorted(r_edges, r) - 1, 0, N_RNG - 1)),
                                snr_peak_db=float(snr), snr_phys_db=float(snr_phys))
        for _ in range(rng.integers(0, max_wrecks + 1)):
            pts, info = _wreck(scene, rng)
            scat += _attenuate(pts, scene.noise_mf, rng, snr_false)[0]
            objs.append(info)
        for _ in range(rng.integers(0, max_schools + 1)):
            pts, info = _school(scene, rng)
            scat += _attenuate(pts, scene.noise_mf, rng, snr_false)[0]
            objs.append(info)
        img = render(scene, scat, rng)
        X.append(np.clip((img - DB_MIN) / (DB_MAX - DB_MIN), 0, 1).astype(np.float16))
        labels.append(dict(present=int(present), n_false=len(objs), **sub_info))
    return np.stack(X), labels
