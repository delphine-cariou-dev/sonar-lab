import numpy as np

from sonar_tp.environment import synthetic_environment
from sonar_tp.propagation import trace
from sonar_tp.ship import offset
from sonar_tp.simulation import PingParams, run_ping


def test_spherical_spreading_isovelocity():
    """Milieu isocélère, sans absorption ni fond proche : TL du trajet direct ≈ 20 log R."""
    z = np.array([0, 6000.0])
    T = np.array([10, 10.0])
    S = np.array([35, 35.0])
    rb = np.array([0, 20000.0])
    zb = np.array([5500, 5500.0])
    res = trace(z, T, S, rb, zb, z_src=2000, f_hz=7000, hs=0, sediment="sable", rmax=8000,
                isovelocity=True, absorption=False, target=(5000, 2000))
    direct = [g for g in res.target_groups if g["ns"] == 0 and g["nb"] == 0][0]
    assert abs(-10 * np.log10(direct["I"]) - 20 * np.log10(5000)) < 1.5
    assert abs(direct["tau"] - 5000 / 1500) < 0.01


def test_ping_ideal_and_noise():
    env = synthetic_environment("hiver")
    lat, lon = env.default_point()
    sub = dict(lat=lat, lon=lon, depth=150.0, heading=0.0)
    la, lo = offset(lat, lon, 8000, 90)
    ship = dict(lat=la, lon=lo, heading=270.0)
    ideal = run_ping(env, ship, sub, PingParams(), aspect_deg=90)
    b = ideal["budget"]
    assert abs(b["EL"] - (b["SL"] - 2 * b["TL"] + b["TS"])) < 0.5
    noisy = run_ping(env, ship, sub, PingParams(bruit=True), aspect_deg=90)
    assert any(abs(d["r_km"] - 8.0) < 0.3 for d in noisy["detections"])


def test_towed_sonar_beats_hull_sonar_under_summer_thermocline():
    """Été : sous-marin à 100 m, 4 km. Le sonar de coque est dans la zone d'ombre,
    le sonar remorqué à 100 m (sous la thermocline) a un trajet direct."""
    env = synthetic_environment("ete")
    lat, lon = env.default_point()
    sub = dict(lat=lat, lon=lon, depth=100.0, heading=0.0)
    la, lo = offset(lat, lon, 4000, 90)
    ship = dict(lat=la, lon=lo, heading=270.0)
    hull = run_ping(env, ship, sub, PingParams(bruit=True), aspect_deg=90)
    vds = run_ping(env, ship, sub, PingParams(bruit=True, sonar="remorque", z_src=100.0, tow=300.0,
                                              f0=1500.0, pulse="LFM", Tp=1.0, B=500.0, SL=220.0, bw_v=30.0),
                   aspect_deg=90)
    assert vds["budget"]["TL"] < hull["budget"]["TL"] - 15
    assert any(g["ns"] == 0 and g["nb"] == 0 for g in vds["eigen"])          # trajet direct
    assert not any(g["ns"] == 0 and g["nb"] == 0 for g in hull["eigen"])     # zone d'ombre
    d_vds = vds["geo"]["dist"] / 1000
    assert any(abs(d["r_km"] - d_vds) < 0.3 for d in vds["detections"])
