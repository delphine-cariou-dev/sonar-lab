import numpy as np

from sonar_tp.environment import synthetic_environment
from sonar_tp.physics import (absorption_francois_garrison, albersheim_snr_db,
                              bottom_reflection_intensity, sound_speed_mackenzie,
                              wenz_noise_db)


def test_sound_speed_order_of_magnitude():
    c = sound_speed_mackenzie(15.0, 35.0, 100.0)
    assert 1500 < c < 1515


def test_sound_speed_increases_with_T_S_z():
    base = sound_speed_mackenzie(10, 35, 500)
    assert sound_speed_mackenzie(11, 35, 500) > base
    assert sound_speed_mackenzie(10, 36, 500) > base
    assert sound_speed_mackenzie(10, 35, 600) > base


def test_absorption_increases_with_frequency():
    a = absorption_francois_garrison(np.array([1e3, 1e4, 1e5]), 10, 35, 100)
    assert np.all(np.diff(a) > 0)
    assert 0.03 < a[0] < 0.1          # ~0.06 dB/km à 1 kHz


def test_wenz_reasonable():
    nl, _ = wenz_noise_db(3000, 10)
    assert 55 < nl < 70


def test_bottom_reflection_bounded():
    th = np.radians(np.linspace(1, 89, 50))
    R2 = bottom_reflection_intensity(th, 1500, "sable")
    assert np.all((R2 >= 0) & (R2 <= 1.0 + 1e-9))


def test_albersheim():
    assert 9 < albersheim_snr_db(0.5, 1e-4) < 10


def test_synthetic_environment():
    env = synthetic_environment("ete")
    assert env.T.shape == (len(env.depth), len(env.lat), len(env.lon))
    assert np.nanmax(env.bathy) > 4000
    assert np.isnan(env.bathy).any()   # il y a de la terre
