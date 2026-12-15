"""
Orchestration d'un ping du sonar de coque vers le sous-marin.

Chaîne : profil T/S à la frégate -> tracé de rayons sur la coupe
frégate -> sous-marin -> trajets propres vers le sous-marin -> écho
(aller-retour, index de cible selon l'aspect) -> signal reçu -> filtre
adapté -> bilan sonar.

Hypothèses (à rappeler en entretien) :
  * milieu stratifié : le profil de célérité ne dépend que de z (profil à la
    frégate, prolongé en profondeur par celui du point le plus profond de la coupe) ;
  * pertes incohérentes (sommes d'intensités), pas d'interférences entre trajets ;
  * aller et retour par les mêmes familles de trajets (réciprocité) ;
  * antenne de réception = antenne d'émission (monostatique), pointée vers la cible.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .physics import (albersheim_snr_db, beam_pattern_power, directivity_index,
                      wenz_noise_db, wind_from_hs)
from .propagation import trace
from .ship import FRIGATE, offset, range_bearing
from .signals import (ca_cfar, effective_bandwidth, make_pulse, matched_filter,
                      peak_decimate, synthesize, to_db)
from .submarine import SUB


@dataclass
class PingParams:
    f0: float = 7000.0         # Hz, fréquence centrale
    pulse: str = "CW"          # "CW" ou "LFM"
    Tp: float = 0.1            # s, durée d'impulsion
    B: float = 1000.0          # Hz, bande (LFM)
    SL: float = 225.0          # dB re 1 µPa @ 1 m
    tilt: float = 0.0          # ° site du faisceau (positif vers le bas)
    bw_v: float = 15.0         # ° ouverture verticale (-3 dB)
    bw_h: float = 10.0         # ° ouverture horizontale (-3 dB)
    houle: bool = False        # surface rugueuse (Hs local)
    bruit: bool = False        # bruit ambiant (Wenz)
    sediment: str = "sable"
    n_rays: int = 1201
    sonar: str = "coque"       # "coque" (sonar de coque) ou "remorque" (sonar remorqué à immersion variable)
    z_src: float = FRIGATE.immersion_sonar   # m, immersion de l'émetteur
    tow: float = 0.0           # m, longueur de remorque (corps remorqué derrière la frégate)
    rmax_min: float = 0.0      # m, portée minimale de la coupe (ex. pour couvrir tout un écran PPI)


def sonar_position(ship, tow):
    """Position horizontale de l'émetteur : sous la frégate, ou à `tow` m dans son sillage."""
    if tow <= 0:
        return dict(lat=ship["lat"], lon=ship["lon"])
    la, lo = offset(ship["lat"], ship["lon"], tow, ship["heading"] + 180.0)
    return dict(lat=la, lon=lo)


def target_strength_sub(aspect_deg):
    """Index de cible générique d'un sous-marin (dB) : ~+10 dB par l'avant/l'arrière,
    ~+25 dB par le travers (reflet spéculaire de la coque)."""
    return 10.0 + 15.0 * abs(np.sin(np.radians(aspect_deg)))


def _ray_profile(env, ship, r, zb, lat_s, lon_s):
    """Profil T/S à la frégate, prolongé sous son fond par celui du point le plus profond."""
    z, T, S = env.profile_at(ship["lat"], ship["lon"])
    fond_ship = env.bathy_at(ship["lat"], ship["lon"])
    k = int(np.argmax(zb))
    if zb[k] > fond_ship + 1:
        _, T2, S2 = env.profile_at(lat_s[k], lon_s[k])
        deep = z > fond_ship
        T = np.where(deep, T2, T)
        S = np.where(deep, S2, S)
    return z, T, S


def reaching_paths(env, ship, sub, p: PingParams):
    """Familles de trajets (ns rebonds surface, nb rebonds fond, intensité I) qui atteignent le sous-marin,
    faisceau omnidirectionnel.

    Sert aux réglages conseillés : sans trajet sans rebond sur le fond (nb = 0), le sous-marin est dans la zone
    d'ombre de la source. Même tracé de rayons que le ping, sans la partie signal."""
    src = sonar_position(ship, p.tow)
    dist, brg = range_bearing(src["lat"], src["lon"], sub["lat"], sub["lon"])
    rmax = dist + 500.0                       # inutile d'aller au-delà du sous-marin
    r_b, z_b, lat_s, lon_s = env.section(src["lat"], src["lon"], brg, rmax, n=700)
    z_b = np.maximum(z_b, 2.0)
    z, T, S = _ray_profile(env, src, r_b, z_b, lat_s, lon_s)
    z_src = float(min(max(p.z_src, 2.0), max(float(z_b[0]) - 5.0, 2.0)))
    res = trace(z, T, S, r_b, z_b, z_src=z_src, f_hz=p.f0, hs=0.0, sediment=p.sediment, rmax=rmax,
                tilt_deg=0.0, beam_fn=lambda th: np.ones_like(th), n_rays=p.n_rays, max_angle=25.0, max_groups=None,
                target=(dist, sub["depth"]))
    return [dict(ns=g["ns"], nb=g["nb"], I=g["I"]) for g in res.target_groups], dist


def run_ping(env, ship, sub, p: PingParams, aspect_deg):
    src = sonar_position(ship, p.tow)
    dist, brg = range_bearing(src["lat"], src["lon"], sub["lat"], sub["lon"])
    rmax = max(dist * 1.25, dist + 2000.0, 4000.0, p.rmax_min)
    r_b, z_b, lat_s, lon_s = env.section(src["lat"], src["lon"], brg, rmax, n=700)
    z_b = np.maximum(z_b, 2.0)
    z, T, S = _ray_profile(env, src, r_b, z_b, lat_s, lon_s)

    hs = env.hs_at(src["lat"], src["lon"])
    beam = lambda th: beam_pattern_power(th, p.tilt, p.bw_v, floor_db=-25.0)  # noqa: E731
    z_src = float(min(max(p.z_src, 2.0), max(float(z_b[0]) - 5.0, 2.0)))   # jamais sous le fond
    res = trace(z, T, S, r_b, z_b, z_src=z_src, f_hz=p.f0,
                hs=hs if p.houle else 0.0, sediment=p.sediment, rmax=rmax,
                tilt_deg=p.tilt, beam_fn=beam, n_rays=p.n_rays,
                target=(dist, sub["depth"]))

    # ---- Échos : couples (aller k, retour l) de familles de trajets ------------
    TS = target_strength_sub(aspect_deg)
    ts_lin = 10 ** (TS / 10)
    sl_lin = 10 ** (p.SL / 10)
    G = res.target_groups
    arrivals, arr_info = [], []
    for gk in G:
        for gl in G:
            P = sl_lin * gk["I"] * gl["I"] * ts_lin
            arrivals.append((gk["tau"] + gl["tau"], P))
            arr_info.append(dict(t=gk["tau"] + gl["tau"], level=10 * np.log10(P),
                                 aller=f"{gk['ns']}S{gk['nb']}F", retour=f"{gl['ns']}S{gl['nb']}F"))
    if arrivals:
        pmax = max(a[1] for a in arrivals)
        keep = [i for i, a in enumerate(arrivals) if a[1] > pmax * 1e-6]
        arrivals = [arrivals[i] for i in keep]
        arr_info = sorted([arr_info[i] for i in keep], key=lambda d: -d["level"])

    tl_target = -10 * np.log10(max(res.target_I, 1e-30))
    EL = 10 * np.log10(sum(a[1] for a in arrivals)) if arrivals else -np.inf

    # ---- Bruit ------------------------------------------------------------------
    wind = float(wind_from_hs(hs))
    NL_spec, NL_comps = wenz_noise_db(p.f0, wind)
    NL_spec = float(NL_spec)
    DI = float(directivity_index(p.bw_h, p.bw_v))
    B_eff = effective_bandwidth(p.pulse, p.Tp, p.B)
    fs = float(max(4 * B_eff, 2000.0))
    noise_power = 10 ** ((NL_spec + 10 * np.log10(fs) - DI) / 10) if p.bruit else 0.0

    # ---- Signal reçu & filtre adapté ----------------------------------------------
    pulse = make_pulse(p.pulse, p.Tp, p.B, fs)
    t_end = max(2 * rmax / 1480.0, (max(a[0] for a in arrivals) + 1.0) if arrivals else 0.0)
    x = synthesize(arrivals, pulse, fs, t_end, noise_power, seed=1)
    y = matched_filter(x, pulse)
    # Partie « signal seul » (mêmes phases, sans bruit) : sert à l'écran PPI
    x_sig = x if not p.bruit else synthesize(arrivals, pulse, fs, t_end, 0.0, seed=1)
    y_sig = y if not p.bruit else matched_filter(x_sig, pulse)
    t = np.arange(len(x)) / fs
    c_mean = 1500.0
    P_x, P_y = np.abs(x) ** 2, np.abs(y) ** 2

    # Plancher d'affichage dans le cas idéal (pas de bruit)
    floor = (EL - 90) if np.isfinite(EL) else 0.0
    lvl_x = to_db(P_x + 10 ** (floor / 10))
    lvl_y = to_db(P_y + 10 ** (floor / 10))

    # Détection
    # Bilan théorique (équation du sonar), calculé même si le bruit n'est pas ajouté au signal
    NL_B = NL_spec + 10 * np.log10(B_eff) - DI
    gain = 10 * np.log10(max(B_eff * p.Tp, 1.0))
    DT = float(albersheim_snr_db(0.5, 1e-6))   # même Pfa que le seuil CFAR
    snr = dict(NL_B=NL_B, gain=gain, DT=DT)
    if np.isfinite(EL):
        snr.update(snr_in=EL - NL_B, snr_out=EL - NL_B + gain, SE=EL - NL_B + gain - DT)
    det = []
    if p.bruit and np.isfinite(EL):
        # fenêtres d'entraînement larges (1 s) et garde couvrant l'étalement des trajets multiples,
        # pour que les échos multitrajets ne masquent pas la cible ; Pfa = 1e-6
        thr = ca_cfar(P_y, n_train=int(1.0 * fs), n_guard=int((p.Tp + 0.3) * fs), pfa=1e-6)
        above = P_y > thr
        # zone aveugle après l'émission (le seuil CFAR n'y est pas fiable : fenêtre incomplète)
        above[: int((2 * p.Tp + 0.4) * fs)] = False
        idx = np.nonzero(above)[0]
        if len(idx):
            # regroupe les franchissements contigus et garde le maximum de chaque paquet
            splits = np.split(idx, np.nonzero(np.diff(idx) > int(fs / B_eff) + 1)[0] + 1)
            for grp in splits:
                k = grp[np.argmax(P_y[grp])]
                det.append(dict(t=float(t[k]), r_km=float(t[k] * c_mean / 2 / 1000), level=float(lvl_y[k])))
        thr_db = to_db(thr + 10 ** (floor / 10))
    else:
        thr_db = None

    # ---- Fenêtre de zoom autour du premier écho -------------------------------------
    t_first = min(a[0] for a in arrivals) if arrivals else dist * 2 / c_mean
    t_last = max(a[0] for a in arrivals) if arrivals else t_first
    z0 = max(t_first - max(0.15, 1.5 * p.Tp), 0)
    z1 = min(t_last + p.Tp + max(0.15, 1.5 * p.Tp), t[-1])
    mz = (t >= z0) & (t <= z1)

    td, lx = peak_decimate(t, lvl_x)
    _, ly = peak_decimate(t, lvl_y)
    tz, lxz = peak_decimate(t[mz], lvl_x[mz], 3000)
    _, lyz = peak_decimate(t[mz], lvl_y[mz], 3000)
    thr_d = peak_decimate(t, thr_db)[1] if thr_db is not None else None
    thr_z = peak_decimate(t[mz], thr_db[mz], 3000)[1] if thr_db is not None else None
    sig_z = x[mz][:: max(1, int(mz.sum() // 3000))]

    rc = 0.5 * (res.r_edges[1:] + res.r_edges[:-1])
    zc = 0.5 * (res.z_edges[1:] + res.z_edges[:-1])

    from .physics import absorption_francois_garrison, sound_speed_mackenzie
    zs_ = z_src
    method = dict(
        n_rays=res.n_rays, ds=res.ds, n_steps=res.n_steps, nr=len(res.r_edges) - 1,
        nz=len(res.z_edges) - 1, dr=float(res.r_edges[1] - res.r_edges[0]),
        dz=float(res.z_edges[1] - res.z_edges[0]), rmax=float(rmax), zmax=float(res.z_edges[-1]),
        wr=res.target_window[0], wz=res.target_window[1], n_section=len(r_b),
        c_src=float(sound_speed_mackenzie(np.interp(zs_, z, T), np.interp(zs_, z, S), zs_)),
        alpha=float(absorption_francois_garrison(p.f0, np.interp(zs_, z, T), np.interp(zs_, z, S), zs_)),
        fs=fs, n_pulse=len(pulse), ray_profile=dict(z=z, T=T, S=S),
    )
    # Détections attribuables au sous-marin : celles qui tombent à l'instant d'arrivée d'un de ses
    # échos (trajet direct OU réfléchi). Un écho passé par le fond arrive plus tard : la distance
    # apparente c·t/2 est alors plus grande que la vraie distance (erreur de distance).
    tol = (0.5 * p.Tp if p.pulse == "CW" else 2.0 / max(B_eff, 1.0)) + 0.05
    strong = [a for a in arr_info if a["level"] > (arr_info[0]["level"] - 30 if arr_info else 0)]
    target_dets = [d for d in det if any(abs(d["t"] - a["t"]) < tol for a in strong)]
    detected = bool(target_dets)
    first_det = min(target_dets, key=lambda d: d["t"]) if target_dets else None
    range_error = (first_det["r_km"] * 1000 - dist) if first_det else None

    warnings = []
    if p.sonar == "coque" and dist > 30000:
        warnings.append(f"Cible à {dist / 1000:.0f} km : bien au-delà de la portée d'un sonar de coque "
                        f"moyenne fréquence (quelques km à une vingtaine de km).")
    if p.sonar == "remorque" and dist > 80000:
        warnings.append(f"Cible à {dist / 1000:.0f} km : au-delà de la portée typique d'un sonar remorqué "
                        f"basse fréquence (quelques dizaines de km).")
    if z_src < p.z_src - 1:
        warnings.append(f"Fond trop proche : émetteur remonté à {z_src:.0f} m.")
    if np.isfinite(EL) and EL < 50 and not p.bruit:
        warnings.append("Écho très faible : probablement sous le bruit ambiant réel — cochez « Bruit ambiant ».")
    if not arrivals:
        warnings.append("Aucun rayon n'atteint le sous-marin : il est dans une zone d'ombre.")

    return dict(
        method=method,
        warnings=warnings,
        stamp=dict(ship=dict(ship), sub=dict(sub), source=src), params={**asdict(p), "z_src": z_src},
        geo=dict(dist=dist, bearing=brg, aspect=aspect_deg),
        section=dict(r=r_b, zb=z_b), grid=dict(r=rc, z=zc, tl=res.tl, shadow=res.shadow, tt=res.travel_time),
        rays=res.rays_plot, eigen=G, arrivals=arr_info,
        budget=dict(SL=p.SL, TL=tl_target, TS=TS, EL=EL, NL_spec=NL_spec, DI=DI, wind=wind, hs=hs,
                    B_eff=B_eff, **snr),
        noise_comps={k: float(v) for k, v in NL_comps.items()},
        series=dict(t=td, lx=lx, ly=ly, thr=thr_d, tz=tz, lxz=lxz, lyz=lyz, thr_z=thr_z,
                    re_z=np.real(sig_z), t_re=t[mz][:: max(1, int(mz.sum() // 3000))],
                    t_first=t_first, floor=floor, fs=fs),
        detections=det, ideal=not p.bruit,
        detected=detected, target_detections=target_dets, range_error=range_error,
        # données brutes (gardées côté serveur, pour l'écran PPI)
        raw=dict(x=x.astype(np.complex64), pulse=pulse.astype(np.complex64),
                 y=y.astype(np.complex64), y_sig=y_sig.astype(np.complex64),
                 x_sig=x_sig.astype(np.complex64), fs=fs, noise_raw=noise_power,
                 noise_mf=noise_power / max(len(pulse), 1), floor=floor, rmax=rmax,
                 B_eff=B_eff, Tp=p.Tp),
    )
