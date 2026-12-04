"""
Son d'un ping : ce qu'entendrait un opérateur au casque.

  * l'impulsion émise, au début ;
  * le signal reçu (échos aux bons instants, bruit s'il est simulé).

Le signal est calculé en bande de base (enveloppe complexe) ; on le remonte
autour de sa vraie fréquence f0 (7 kHz pour le sonar de coque, 1,5 kHz pour
le sonar remorqué, toutes deux audibles) : s(t) = Re{ x(t) · e^(j2πf0 t) }.

Les niveaux réels couvrent plus de 100 dB : inaudible tel quel. On applique
donc un gain automatique (comme un opérateur règle son casque) :
  * avec bruit : le bruit est calé à un niveau faible et constant ; un écho
    ressort d'autant plus que son rapport signal/bruit est grand ;
  * sans bruit : l'écho le plus fort est calé à un niveau confortable.
Les échos très forts sont compressés sur leur ENVELOPPE (en bande de base) :
|x| -> A·tanh(|x|/A). On ne touche pas à la phase, donc aucune harmonique
parasite n'est créée (contrairement à un écrêtage du signal audio).
"""
from __future__ import annotations

import base64
import io
import wave

import numpy as np
from scipy.signal import resample_poly

RATE = 22050


def _upconvert(xb, fs, f0, rate=RATE):
    """Bande de base (fs) -> signal réel audio (rate) centré sur f0."""
    up, down = int(rate), int(round(fs))
    g = np.gcd(up, down)
    xa = resample_poly(xb, up // g, down // g)
    t = np.arange(len(xa)) / rate
    return np.real(xa * np.exp(2j * np.pi * f0 * t))


def make_audio(res, max_seconds=30.0, gap=0.0):
    raw, p = res["raw"], res["params"]
    fs, f0 = raw["fs"], p["f0"]
    x = np.asarray(raw["x"], dtype=complex)
    last = max((a["t"] for a in res["arrivals"]), default=len(x) / fs)
    n = int(min(last + 1.5, max_seconds, len(x) / fs) * fs)
    x = x[:n]

    if raw["noise_raw"] > 0:
        x = x * (0.05 / np.sqrt(raw["noise_raw"]))             # bruit ≈ 0,05 rms
    else:
        x = x * (0.55 / max(float(np.max(np.abs(x))), 1e-30))  # écho max ≈ 0,55

    # compression d'enveloppe (pas d'harmoniques) : |x| -> A tanh(|x| / A)
    A = 0.6
    a = np.abs(x)
    x = np.where(a > 0, x / np.maximum(a, 1e-30) * A * np.tanh(a / A), 0)

    rx = _upconvert(x, fs, f0)
    tx = 0.85 * _upconvert(np.asarray(raw["pulse"], dtype=complex), fs, f0)
    out = rx.copy()
    out[:len(tx)] += tx                                         # l'émission recouvre le début
    # niveau : crête normalisée à -1 dBFS
    out *= 0.89 / max(float(np.max(np.abs(out))), 1e-9)
    # 0,6 s de silence au début : certains casques (Bluetooth) coupent le début d'un son
    lead = np.zeros(int(0.6 * RATE))
    lead_tail = np.linspace(0, 1, int(0.01 * RATE))
    out[:len(lead_tail)] *= lead_tail
    out = np.concatenate([lead, out])
    # fondu de sortie (évite un clic)
    k = int(0.05 * RATE)
    out[-k:] *= np.linspace(1, 0, k)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((out * 32767).astype(np.int16).tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), len(out) / RATE
