"""
Propagation par tracé de rayons (2D, coupe verticale r-z).

* célérité dépendant de la profondeur seulement c(z) (milieu stratifié),
* bathymétrie dépendant de la distance zb(r) avec réflexion sur fond incliné,
* pertes : absorption α(z), réflexion de surface (houle), réflexion de fond
  (Rayleigh fluide/fluide),
* champ de pertes de propagation (TL) incohérent par densité d'énergie des
  rayons (méthode « ray counting »), lissé.

Équations des rayons (forme de BELLHOP) en abscisse curviligne s :
    dr/ds = c ξ,   dz/ds = c ζ,   dξ/ds = 0,   dζ/ds = -(1/c²) dc/dz
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter, label

from .physics import (absorption_francois_garrison, bottom_reflection_intensity,
                      sound_speed_mackenzie, surface_reflection_intensity)


@dataclass
class RayResult:
    r_edges: np.ndarray
    z_edges: np.ndarray
    intensity: np.ndarray      # (nz, nr) intensité relative à 1 m dans l'axe
    travel_time: np.ndarray    # (nz, nr) temps de trajet aller (s)
    tl: np.ndarray             # (nz, nr) dB
    rays_plot: list            # [(r, z), ...] sous-ensemble pour affichage
    bottom_hits: dict          # r, tau, theta, E, ray
    surface_hits: dict
    target_groups: list        # [{ns, nb, I, tau}]
    target_I: float
    n_rays: int
    ds: float
    target_window: tuple = (0.0, 0.0)   # demi-largeurs (wr, wz) de la fenêtre autour de la cible
    n_steps: int = 0
    shadow: np.ndarray | None = None    # (nz, nr) True = zone d'ombre (aucun trajet sans rebond sur le fond)


def _fine_profile(z_prof, c_prof, zmax, dz=1.0):
    zf = np.arange(0.0, zmax + 50.0, dz)
    cf = np.interp(zf, z_prof, c_prof)
    gf = np.gradient(cf, dz)
    return zf, cf, gf


def trace(z_prof, T_prof, S_prof, r_b, z_b, z_src, f_hz, hs, sediment,
          rmax, tilt_deg=0.0, beam_fn=None, n_rays=1201, max_angle=85.0, max_groups=8,
          isovelocity=False, absorption=True, eta_surface=0.5,
          target=None, nr=420, nz=220, n_plot=45, seed=0):
    """Trace un éventail de rayons et calcule le champ de TL.

    target : (r_t, z_t) ou None — collecte des trajets passant près de la cible.
    """
    zmax = float(max(z_b.max(), z_src + 10.0) * 1.03 + 5.0)

    if isovelocity:
        c_prof = np.full_like(z_prof, 1500.0)
    else:
        c_prof = sound_speed_mackenzie(T_prof, S_prof, z_prof)
    zf, cf, gf = _fine_profile(z_prof, c_prof, zmax)
    if absorption:
        a_prof = absorption_francois_garrison(f_hz, T_prof, S_prof, z_prof) / 1000.0  # dB/m
    else:
        a_prof = np.zeros_like(z_prof)
    af = np.interp(zf, z_prof, a_prof)
    nzf = len(zf)

    dzb = np.gradient(z_b, r_b)

    def C(z):
        idx = np.clip(z, 0, nzf - 2).astype(int)
        frac = np.clip(z, 0, nzf - 2) - idx
        return cf[idx] + (cf[idx + 1] - cf[idx]) * frac, gf[idx]

    # Pas d'intégration : assez fin pour la hauteur d'eau (petits fonds = rebonds fréquents),
    # mais borné pour garder un temps de calcul raisonnable (≤ ~15 000 pas).
    ds = min(rmax / 1400.0, max(float(z_b.max()) / 25.0, 1.0))
    ds = max(ds, 2.6 * rmax / 15000.0)
    nmax = int(2.6 * rmax / ds) + 10
    # Mémoire : on limite le nombre total de points stockés (~8 millions)
    if nmax * n_rays > 8e6:
        n_rays = max(301, int(8e6 / nmax) // 2 * 2 + 1)

    # --- conditions initiales -------------------------------------------------
    theta0 = np.linspace(-max_angle, max_angle, n_rays)  # >0 vers le bas
    dtheta = np.radians(theta0[1] - theta0[0])
    th = np.radians(theta0)
    c0, _ = C(np.full(n_rays, float(z_src)))
    xi = np.cos(th) / c0
    zeta = np.sin(th) / c0
    r = np.zeros(n_rays)
    z = np.full(n_rays, float(z_src))
    tau = np.zeros(n_rays)
    B = beam_fn(theta0) if beam_fn is not None else np.ones(n_rays)
    E = B * np.cos(th) * dtheta / 2.0      # fraction de puissance portée par le rayon
    ns = np.zeros(n_rays, dtype=np.int16)
    nb = np.zeros(n_rays, dtype=np.int16)
    alive = np.ones(n_rays, dtype=bool)

    tmax = 2.6 * rmax / 1450.0

    R = np.full((nmax, n_rays), np.nan, dtype=np.float32)
    Z = np.full((nmax, n_rays), np.nan, dtype=np.float32)
    TAU = np.zeros((nmax, n_rays), dtype=np.float32)
    W = np.zeros((nmax, n_rays), dtype=np.float32)     # E * ds
    SIG = np.zeros((nmax, n_rays), dtype=np.int16) if target is not None else None

    bh = {k: [] for k in ("r", "tau", "theta", "E", "ray")}
    sh = {k: [] for k in ("r", "tau", "theta", "E", "ray")}
    ray_ids = np.arange(n_rays)

    k_last = 0
    for k in range(nmax):
        if not alive.any():
            break
        k_last = k
        c, g = C(z)
        # RK2 (point milieu)
        zm = z + 0.5 * ds * c * zeta
        zeta_m = zeta - 0.5 * ds * g / c**2
        cm, gm = C(np.abs(zm))
        dr = ds * cm * xi
        dz = ds * cm * zeta_m
        r_new = r + np.where(alive, dr, 0)
        z_new = z + np.where(alive, dz, 0)
        zeta = np.where(alive, zeta - ds * gm / cm**2, zeta)
        tau = tau + np.where(alive, ds / cm, 0)
        idx_a = np.clip(np.abs(zm), 0, nzf - 1).astype(int)
        E = np.where(alive, E * 10 ** (-af[idx_a] * ds / 10.0), E)
        r, z = r_new, z_new

        # --- surface ---------------------------------------------------------
        m = alive & (z < 0)
        if m.any():
            z[m] = -z[m]
            zeta[m] = -zeta[m]
            cs, _ = C(np.zeros(m.sum()))
            thg = np.arctan2(np.abs(zeta[m]), np.abs(xi[m]))
            sh["r"].append(r[m].copy()); sh["tau"].append(tau[m].copy())
            sh["theta"].append(thg); sh["E"].append(E[m].copy()); sh["ray"].append(ray_ids[m])
            E[m] *= surface_reflection_intensity(thg, f_hz, cs, hs, eta_surface)
            ns[m] += 1

        # --- fond ------------------------------------------------------------
        zbot = np.interp(r, r_b, z_b)
        m = alive & (z > zbot)
        if m.any():
            s = np.interp(r[m], r_b, dzb)
            nrm = np.sqrt(1 + s**2)
            nr_, nz_ = -s / nrm, 1.0 / nrm          # normale vers le sédiment
            cb, _ = C(zbot[m])
            tr, tz = cb * xi[m], cb * zeta[m]         # vecteur unitaire du rayon
            dot = tr * nr_ + tz * nz_
            thg = np.arcsin(np.clip(np.abs(dot), 0, 1))
            bh["r"].append(r[m].copy()); bh["tau"].append(tau[m].copy())
            bh["theta"].append(thg); bh["E"].append(E[m].copy()); bh["ray"].append(ray_ids[m])
            tr2 = tr - 2 * dot * nr_
            tz2 = tz - 2 * dot * nz_
            xi[m] = tr2 / cb
            zeta[m] = tz2 / cb
            z[m] = np.minimum(2 * zbot[m] - z[m], zbot[m] - 0.05)
            z[m] = np.maximum(z[m], 0.0)
            E[m] *= bottom_reflection_intensity(thg, cb, sediment)
            nb[m] += 1

        alive &= (r >= 0) & (r <= rmax) & (E > 1e-19) & (tau < tmax)
        R[k] = np.where(alive, r, np.nan)
        Z[k] = np.where(alive, z, np.nan)
        TAU[k] = tau
        W[k] = np.where(alive, E * ds, 0.0)
        if SIG is not None:
            SIG[k] = ns * 64 + nb

    R, Z, TAU, W = R[:k_last + 1], Z[:k_last + 1], TAU[:k_last + 1], W[:k_last + 1]

    # --- champ d'intensité par densité d'énergie --------------------------------
    r_edges = np.linspace(0, rmax, nr + 1)
    z_edges = np.linspace(0, zmax, nz + 1)
    ok = np.isfinite(R) & (W > 0)
    rr, zz, ww, tt = R[ok], Z[ok], W[ok], TAU[ok]
    H, _, _ = np.histogram2d(zz, rr, bins=[z_edges, r_edges], weights=ww)
    Ht, _, _ = np.histogram2d(zz, rr, bins=[z_edges, r_edges], weights=ww * tt)
    Hs_ = gaussian_filter(H, (1.2, 1.2))
    Hts = gaussian_filter(Ht, (1.2, 1.2))
    drr = r_edges[1] - r_edges[0]
    dzz = z_edges[1] - z_edges[0]
    rc = 0.5 * (r_edges[1:] + r_edges[:-1])
    I = 2.0 * Hs_ / (np.maximum(rc, drr)[None, :] * drr * dzz)
    with np.errstate(invalid="ignore", divide="ignore"):
        T_grid = np.where(Hs_ > 0, Hts / Hs_, np.nan)
    tl = -10 * np.log10(np.maximum(I, 1e-16))
    # masque sous le fond
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    below = zc[:, None] > np.interp(rc, r_b, z_b)[None, :]
    tl = np.where(below, np.nan, tl)

    # --- zone d'ombre : eau qu'aucun rayon n'atteint sans avoir touché le fond ------------
    # (trajets directs et réfléchis en surface comptent comme « éclairants »)
    shadow = None
    if SIG is not None:
        no_bottom = ok & ((SIG[:k_last + 1] % 64) == 0)
        Hd, _, _ = np.histogram2d(Z[no_bottom], R[no_bottom], bins=[z_edges, r_edges])
        lit = gaussian_filter((Hd > 0).astype(float), (1.0, 1.0)) > 0.2
        # nettoyage des artefacts dus au nombre fini de rayons :
        # fermeture morphologique (bouche les fentes entre rayons voisins) ...
        lit = binary_closing(lit, structure=np.ones((3, 3)), iterations=3, border_value=1)
        shadow = (~lit) & (~below)
        # ... puis suppression des petites taches d'ombre ou de lumière isolées
        min_cells = max(40, int(0.002 * shadow.size))
        lab, n = label(shadow)
        if n:
            sizes = np.bincount(lab.ravel())
            shadow &= sizes[lab] >= min_cells
        lab, n = label(~shadow & ~below)
        if n:
            sizes = np.bincount(lab.ravel())
            small_lit = (sizes[lab] < min_cells) & (lab > 0)
            shadow |= small_lit
        shadow[:, :2] = False                   # pas d'ombre au pied du sonar (résolution)

    # --- rayons à afficher -------------------------------------------------------
    rays_plot = []
    sel = np.linspace(0, n_rays - 1, n_plot).astype(int)
    step = max(1, R.shape[0] // 400)
    for i in sel:
        ri, zi = R[::step, i], Z[::step, i]
        good = np.isfinite(ri)
        if good.sum() > 2:
            rays_plot.append((ri[good].astype(float), zi[good].astype(float), float(theta0[i]), float(B[i])))

    # --- trajets vers la cible ------------------------------------------------------
    groups, I_t = [], 1e-16
    wr = wz = 0.0
    if target is not None:
        rt, zt = target
        wr, wz = max(2 * drr, 60.0), max(2 * dzz, 8.0)
        SIG_ = SIG[:k_last + 1]
        mt = ok & (np.abs(R - rt) < wr) & (np.abs(Z - zt) < wz)
        if mt.any():
            sig = SIG_[mt].astype(int)
            w = W[mt].astype(float)
            t = TAU[mt].astype(float)
            norm = 2.0 / (max(rt, 1.0) * (2 * wr) * (2 * wz))
            steps_idx, rays_idx = np.nonzero(mt)
            keys, inv = np.unique(sig, return_inverse=True)
            for kk, key in enumerate(keys):
                sel_k = inv == kk
                Ik = norm * w[sel_k].sum()
                tk = float((w[sel_k] * t[sel_k]).sum() / w[sel_k].sum())
                # rayon représentatif (le plus énergétique) pour l'affichage
                jbest = int(np.argmax(np.where(sel_k, w, -1)))
                k_s, k_r = int(steps_idx[jbest]), int(rays_idx[jbest])
                stride = max(1, k_s // 300)
                path_r = R[:k_s + 1:stride, k_r].astype(float)
                path_z = Z[:k_s + 1:stride, k_r].astype(float)
                groups.append(dict(ns=int(key // 64), nb=int(key % 64), I=float(Ik), tau=tk,
                                   theta0=float(theta0[k_r]), path=(path_r, path_z)))
            groups.sort(key=lambda d: -d["I"])
            I_t = sum(g["I"] for g in groups)
            groups = groups[:max_groups]

    def cat(d):
        return {k: (np.concatenate(v) if v else np.array([])) for k, v in d.items()}

    return RayResult(
        r_edges=r_edges, z_edges=z_edges, intensity=I, travel_time=T_grid, tl=tl,
        rays_plot=rays_plot, bottom_hits=cat(bh), surface_hits=cat(sh),
        target_groups=groups, target_I=float(I_t), n_rays=n_rays, ds=ds,
        target_window=(float(wr), float(wz)), n_steps=int(k_last + 1), shadow=shadow,
    )
