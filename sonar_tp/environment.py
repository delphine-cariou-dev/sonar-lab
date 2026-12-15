"""
Environnement océanique : bathymétrie, température, salinité, houle (Hs).

Deux sources :
  * un environnement synthétique inspiré du Golfe de Gascogne (plateau,
    talus, canyons, panache de la Loire, eau méditerranéenne vers 1000 m,
    tourbillon chaud), en version été ou hiver ;
  * un fichier NetCDF produit par scripts/telecharger_copernicus.py
    (Copernicus Marine : GLO PHY + GLO WAV).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from .physics import sound_speed_mackenzie, wind_from_hs

M_PER_DEG = 111_195.0


@dataclass
class Environment:
    name: str
    lon: np.ndarray            # (nx,)
    lat: np.ndarray            # (ny,)
    depth: np.ndarray          # (nz,) niveaux verticaux (m)
    bathy: np.ndarray          # (ny, nx) profondeur du fond (m), NaN = terre
    T: np.ndarray              # (nz, ny, nx) °C
    S: np.ndarray              # (nz, ny, nx) psu
    hs: np.ndarray             # (ny, nx) hauteur significative (m)
    description: str = ""
    date: str = ""
    tp: np.ndarray | None = None   # (ny, nx) période pic de la houle (s), optionnelle
    _c: np.ndarray | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    @property
    def c(self):
        if self._c is None:
            zz = self.depth[:, None, None]
            self._c = sound_speed_mackenzie(self.T, self.S, zz)
        return self._c

    def _idx(self, lat, lon):
        j = int(np.clip(np.round((lat - self.lat[0]) / (self.lat[1] - self.lat[0])), 0, len(self.lat) - 1))
        i = int(np.clip(np.round((lon - self.lon[0]) / (self.lon[1] - self.lon[0])), 0, len(self.lon) - 1))
        return j, i

    def bathy_at(self, lat, lon):
        j, i = self._idx(lat, lon)
        return float(self.bathy[j, i])

    def hs_at(self, lat, lon):
        j, i = self._idx(lat, lon)
        v = float(self.hs[j, i])
        if np.isnan(v):  # côte : plus proche valeur valide
            valid = ~np.isnan(self.hs)
            jj, ii = np.nonzero(valid)
            k = np.argmin((jj - j) ** 2 + (ii - i) ** 2)
            v = float(self.hs[jj[k], ii[k]])
        return v

    def tp_at(self, lat, lon):
        """Période pic (s) ; à défaut, estimée depuis Hs (mer de vent, Tp ≈ 4.5 √Hs)."""
        if self.tp is not None:
            j, i = self._idx(lat, lon)
            v = float(self.tp[j, i])
            if np.isfinite(v):
                return v
        return float(4.5 * np.sqrt(max(self.hs_at(lat, lon), 0.05)))

    def is_sea(self, lat, lon):
        if not (self.lat[0] <= lat <= self.lat[-1] and self.lon[0] <= lon <= self.lon[-1]):
            return False
        return np.isfinite(self.bathy_at(lat, lon))

    def default_point(self):
        """Point de départ : le plus proche du centre en eau profonde (> 1000 m, sinon > 100 m)."""
        LON, LAT = np.meshgrid(self.lon, self.lat)
        b = np.nan_to_num(self.bathy, nan=0)
        ok = b > 1000
        if not ok.any():
            ok = b > 100
        if not ok.any():
            ok = np.isfinite(self.bathy)
        d = (LAT - self.lat.mean()) ** 2 + ((LON - self.lon.mean()) * np.cos(np.radians(self.lat.mean()))) ** 2
        d = np.where(ok, d, np.inf)
        j, i = np.unravel_index(np.argmin(d), d.shape)
        return float(self.lat[j]), float(self.lon[i])

    def profile_at(self, lat, lon):
        """Profils T(z), S(z) au point de grille le plus proche."""
        j, i = self._idx(lat, lon)
        return self.depth.copy(), self.T[:, j, i].copy(), self.S[:, j, i].copy()

    def layer(self, name, depth_m=0.0):
        """Champ 2D à afficher sur la carte."""
        if name == "bathy":
            return self.bathy
        if name == "hs":
            return np.where(np.isnan(self.bathy), np.nan, self.hs)
        if name == "wind":       # vent déduit de la houle (pas une donnée Copernicus)
            return np.where(np.isnan(self.bathy), np.nan, wind_from_hs(self.hs))
        k = int(np.argmin(np.abs(self.depth - depth_m)))
        field_ = {"T": self.T, "S": self.S, "c": self.c}[name][k]
        # masque sous le fond
        return np.where(np.isnan(self.bathy) | (self.bathy < self.depth[k]), np.nan, field_)

    def section(self, lat, lon, az_deg, rmax, n=600):
        """Bathymétrie le long d'une radiale (r en m, zb en m positifs, lat, lon)."""
        r = np.linspace(0.0, rmax, n)
        az = np.radians(az_deg)
        lat_s = lat + r * np.cos(az) / M_PER_DEG
        lon_s = lon + r * np.sin(az) / (M_PER_DEG * np.cos(np.radians(lat)))
        zb = self._bilinear(self.bathy, lat_s, lon_s)
        zb = np.where(np.isnan(zb), 0.0, zb)  # terre = profondeur nulle
        return r, np.maximum(zb, 0.0), lat_s, lon_s

    def _bilinear(self, F, lat_q, lon_q):
        fy = (np.asarray(lat_q) - self.lat[0]) / (self.lat[1] - self.lat[0])
        fx = (np.asarray(lon_q) - self.lon[0]) / (self.lon[1] - self.lon[0])
        fy = np.clip(fy, 0, len(self.lat) - 1.001)
        fx = np.clip(fx, 0, len(self.lon) - 1.001)
        j0 = np.floor(fy).astype(int)
        i0 = np.floor(fx).astype(int)
        wy = fy - j0
        wx = fx - i0
        F00, F01 = F[j0, i0], F[j0, i0 + 1]
        F10, F11 = F[j0 + 1, i0], F[j0 + 1, i0 + 1]
        out = (F00 * (1 - wx) * (1 - wy) + F01 * wx * (1 - wy)
               + F10 * (1 - wx) * wy + F11 * wx * wy)
        # près de la côte : si un coin est NaN, on prend le plus proche voisin
        near = F[np.round(fy).astype(int), np.round(fx).astype(int)]
        return np.where(np.isnan(out), near, out)


# ---------------------------------------------------------------------------
# Environnement synthétique
# ---------------------------------------------------------------------------
DEPTH_LEVELS = np.unique(np.concatenate([
    np.arange(0, 100, 5), np.arange(100, 500, 20),
    np.arange(500, 2000, 100), np.arange(2000, 5201, 200),
])).astype(float)

# Profil de fond « Golfe de Gascogne » (NACW, eau méditerranéenne, NADW)
_Z_TAB = np.array([0, 50, 100, 200, 400, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5200])
_T_TAB = np.array([12.6, 12.4, 12.1, 11.8, 11.2, 10.8, 10.5, 10.3, 9.7, 7.4, 4.4, 2.8, 2.6, 2.5])
_S_TAB = np.array([35.62, 35.62, 35.63, 35.63, 35.62, 35.64, 35.75, 35.95, 35.88, 35.55, 35.08, 34.96, 34.92, 34.90])


def synthetic_environment(season="ete", seed=7):
    rng = np.random.default_rng(seed)
    lon = np.arange(-9.0, -2.95, 0.05)
    lat = np.arange(45.0, 48.55, 0.05)
    LON, LAT = np.meshgrid(lon, lat)

    # Coordonnées locales (km) autour de 46.8N
    x = (LON + 6.0) * 111.2 * np.cos(np.radians(46.8))
    y = (LAT - 46.8) * 111.2

    # Côte (Bretagne sud / Vendée) : droite orientée NO-SE, au NE du domaine
    def signed_dist(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        nrm = np.hypot(dx, dy)
        return ((px - ax) * dy - (py - ay) * dx) / nrm

    def km(lon_, lat_):
        return (lon_ + 6.0) * 111.2 * np.cos(np.radians(46.8)), (lat_ - 46.8) * 111.2

    c1, c2 = km(-5.2, 48.6), km(-1.6, 46.0)
    d_coast = signed_dist(x, y, *c1, *c2)          # >0 côté large
    b1, b2 = km(-9.6, 48.2), km(-2.6, 44.6)
    d_break = signed_dist(x, y, *b1, *b2)          # >0 au-delà du talus

    # Bruit spatial lisse
    noise = gaussian_filter(rng.standard_normal(LON.shape), 3.0)
    noise /= np.abs(noise).max()

    # Plateau : 20 m à la côte -> ~160 m au talus
    shelf_w = signed_dist(*c1, *b1, *b2)  # largeur approx du plateau (négative)
    frac = np.clip(d_coast / max(abs(shelf_w), 1.0), 0, 1)
    shelf = 20 + 140 * frac**0.8 + 12 * noise
    # Talus + canyons
    along = (x * 0.55 + y * 0.83)  # coordonnée le long du talus
    canyons = 1 + 0.6 * np.maximum(np.sin(along / 9.0), 0) ** 6
    slope = 0.5 * (1 + np.tanh((d_break * canyons - 18.0) / 14.0))
    abyss = 4600 + 250 * noise
    depth = shelf + (abyss - shelf) * slope
    # Mont sous-marin pour l'intérêt pédagogique
    sx, sy = km(-7.6, 46.0)
    depth -= 2600 * np.exp(-(((x - sx) ** 2 + (y - sy) ** 2) / (2 * 14.0**2)))
    depth = np.where(d_coast < 0, np.nan, np.maximum(depth, 5.0))

    nz = len(DEPTH_LEVELS)
    zz = DEPTH_LEVELS[:, None, None]
    Tb = np.interp(DEPTH_LEVELS, _Z_TAB, _T_TAB)[:, None, None] * np.ones((nz, *LON.shape))
    Sb = np.interp(DEPTH_LEVELS, _Z_TAB, _S_TAB)[:, None, None] * np.ones((nz, *LON.shape))

    # Gradient méridien de surface (plus chaud au sud)
    lat_grad = -0.6 * (LAT - 46.8)

    if season == "ete":
        mld = 22 + 10 * noise + 6 * (LAT - 46.8)               # couche de mélange (m)
        warm = 6.5 + 1.0 * noise + lat_grad                     # excès de chaleur en surface
        thermo = 0.5 * (1 - np.tanh((zz - mld) / 9.0))
        T = Tb + warm * thermo
        # Bourrelet froid sur le plateau (eau de fond hivernale piégée)
        on_shelf = (1 - slope)
        T -= 0.8 * on_shelf * np.clip((zz - 40) / 60, 0, 1)
    else:  # hiver : couche mélangée profonde, surface froide
        mld = 160 + 40 * noise
        cool = -1.2 + 0.5 * noise + 0.5 * lat_grad
        thermo = 0.5 * (1 - np.tanh((zz - mld) / 30.0))
        T = Tb + cool * thermo
        T = np.maximum(T, Tb.min())

    S = Sb.copy()
    # Panache de la Loire : dessalure de surface près de la côte (NE)
    lx, ly = km(-2.4, 47.1)
    plume = np.exp(-(((x - lx) ** 2 + (y - ly) ** 2) / (2 * 45.0**2)))
    plume_depth = 0.5 * (1 - np.tanh((zz - 12.0) / 5.0))
    S -= (2.2 if season == "ete" else 1.2) * plume * plume_depth

    # Tourbillon anticyclonique chaud (« swoddy ») au large
    ex, ey = km(-6.2, 45.6)
    eddy = np.exp(-(((x - ex) ** 2 + (y - ey) ** 2) / (2 * 25.0**2)))
    T += 0.9 * eddy * np.exp(-zz / 500.0) * (zz > 30)
    S += 0.06 * eddy * np.exp(-zz / 500.0)

    # Houle : plus forte au large (NO), atténuée sur le plateau
    hs = (1.4 if season == "ete" else 3.2) + (0.9 if season == "ete" else 1.8) * np.clip(-x / 250 + 0.3, 0, 1.2)
    hs = hs * (0.75 + 0.25 * slope) + 0.25 * noise
    hs = np.where(np.isnan(depth), np.nan, np.maximum(hs, 0.2))

    label = "Été" if season == "ete" else "Hiver"
    return Environment(
        name=f"Synthétique · {label}",
        lon=lon, lat=lat, depth=DEPTH_LEVELS.copy(), bathy=depth,
        T=T.astype(float), S=S.astype(float), hs=hs,
        description=f"Environnement synthétique inspiré du Golfe de Gascogne ({label.lower()})",
        date=label,
    )


# ---------------------------------------------------------------------------
# Lecture du NetCDF Copernicus préparé
# ---------------------------------------------------------------------------
def load_netcdf_environment(path):
    """Charge le fichier écrit par scripts/telecharger_copernicus.py."""
    import xarray as xr  # import local : dépendance optionnelle

    ds = xr.open_dataset(path)
    lat = ds["latitude"].values.astype(float)
    lon = ds["longitude"].values.astype(float)
    depth = ds["depth"].values.astype(float)
    if lat[0] > lat[-1]:
        ds = ds.isel(latitude=slice(None, None, -1))
        lat = lat[::-1]
    bathy = ds["deptho"].values.astype(float)
    T = ds["thetao"].values.astype(float)
    S = ds["so"].values.astype(float)
    hs = ds["VHM0"].values.astype(float)

    # Remplissage sous le fond (valeur valide la plus profonde) pour pouvoir
    # tracer des rayons sur toute la colonne ; on prolonge aussi en surface.
    for arr in (T, S):
        for k in range(1, arr.shape[0]):
            m = np.isnan(arr[k])
            arr[k][m] = arr[k - 1][m]
        for k in range(arr.shape[0] - 2, -1, -1):
            m = np.isnan(arr[k])
            arr[k][m] = arr[k + 1][m]
    # Points de terre : T/S quelconques (masqués à l'affichage)
    T = np.where(np.isnan(T), 12.0, T)
    S = np.where(np.isnan(S), 35.5, S)
    # Ajoute un niveau z=0 si absent (le modèle commence à ~0.5 m)
    if depth[0] > 0:
        depth = np.concatenate([[0.0], depth])
        T = np.concatenate([T[:1], T])
        S = np.concatenate([S[:1], S])
    # Hs : comble les trous côtiers par diffusion simple
    hs_f = np.where(np.isnan(hs), np.nanmean(hs), hs)
    hs = np.where(np.isnan(hs), gaussian_filter(hs_f, 2), hs)
    tp = ds["VTPK"].values.astype(float) if "VTPK" in ds else None

    date = str(ds.attrs.get("date", ""))
    return Environment(
        name=f"Copernicus · {date}" if date else "Copernicus",
        lon=lon, lat=lat, depth=depth, bathy=bathy, T=T, S=S, hs=hs, tp=tp,
        description=ds.attrs.get("description", "Copernicus Marine Service (GLO PHY + GLO WAV)"),
        date=date,
    )
