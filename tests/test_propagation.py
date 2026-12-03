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
