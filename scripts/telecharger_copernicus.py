"""
Téléchargement des données Copernicus Marine autour de la Bretagne et
construction d'un fichier NetCDF unique lisible par Sonar Lab.

Contenu du fichier produit (grille de la physique) :
    deptho (lat, lon)          bathymétrie du modèle (m, positive)
    thetao (depth, lat, lon)   température potentielle (°C), moyenne journalière
    so     (depth, lat, lon)   salinité (psu), moyenne journalière
    VHM0   (lat, lon)          hauteur significative des vagues Hs (m), instantané
    VTPK   (lat, lon)          période pic (s)
    VMDR   (lat, lon)          direction moyenne de provenance (°)

Produits utilisés (par défaut, régionaux IBI à 1/36° ≈ 3 km) :
    IBI_ANALYSISFORECAST_PHY_005_001  -> T, S, bathymétrie
    IBI_ANALYSISFORECAST_WAV_005_005  -> Hs, Tp, direction
Option --produit glo : produits globaux à 1/12° (≈ 9 km).

Prérequis (une seule fois) :
    pip install copernicusmarine xarray netCDF4
    copernicusmarine login          # compte gratuit sur marine.copernicus.eu

Exemples :
    python scripts/telecharger_copernicus.py
    python scripts/telecharger_copernicus.py --date 2026-08-15
    python scripts/telecharger_copernicus.py --zone iroise --date 2026-01-20
    python scripts/telecharger_copernicus.py --bbox -6 -3 47 49 --sortie data/perso.nc
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Jeux de données (identifiants du catalogue Copernicus Marine)
# ---------------------------------------------------------------------------
PRODUITS = {
    "ibi": dict(
        phy="cmems_mod_ibi_phy_anfc_0.027deg-3D_P1D-m",
        phy_vars=["thetao", "so"],
        static="cmems_mod_ibi_phy_anfc_0.027deg-3D_static",
        wav="cmems_mod_ibi_wav_anfc_0.027deg_PT1H-i",
        label="IBI (Iberia-Biscay-Ireland) 1/36°",
    ),
    "glo": dict(
        phy=None,  # T et S sont dans deux jeux séparés en global
        phy_t="cmems_mod_glo_phy-thetao_anfc_0.083deg_P1D-m",
        phy_s="cmems_mod_glo_phy-so_anfc_0.083deg_P1D-m",
        static="cmems_mod_glo_phy_anfc_0.083deg_static",
        wav="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        label="Global 1/12°",
    ),
}
WAV_VARS = ["VHM0", "VTPK", "VMDR"]

ZONES = {
    # lon_min, lon_max, lat_min, lat_max
    "bretagne": (-8.0, -1.8, 46.0, 49.5),   # Manche ouest, Iroise, Bretagne sud, talus
    "iroise": (-6.5, -4.2, 47.6, 48.9),     # Mer d'Iroise, front d'Ouessant
    "talus": (-9.0, -4.0, 45.5, 48.5),      # Talus continental et plaine abyssale
}


def _open(copernicusmarine, dataset_id, variables, bbox, t0=None, t1=None,
          zmax=None, dataset_part=None):
    lon0, lon1, lat0, lat1 = bbox
    kw = dict(
        dataset_id=dataset_id, variables=variables,
        minimum_longitude=lon0, maximum_longitude=lon1,
        minimum_latitude=lat0, maximum_latitude=lat1,
    )
    if t0 is not None:
        kw.update(start_datetime=t0, end_datetime=t1)
    if zmax is not None:
        kw.update(minimum_depth=0.0, maximum_depth=zmax)
    if dataset_part is not None:
        kw.update(dataset_part=dataset_part)
    print(f"  · {dataset_id}  {variables}")
    return copernicusmarine.open_dataset(**kw)


def _bathymetrie(copernicusmarine, dataset_id, bbox):
    """Les jeux 'static' sont parfois découpés en parties : on essaie les deux."""
    try:
        ds = _open(copernicusmarine, dataset_id, ["deptho"], bbox, dataset_part="bathy")
    except Exception:
        ds = _open(copernicusmarine, dataset_id, ["deptho"], bbox)
    return ds["deptho"]


def telecharger(date: dt.date, bbox, produit="ibi", heure_houle=12, zmax=5500.0):
    import copernicusmarine
    import xarray as xr

    p = PRODUITS[produit]
    jour = date.strftime("%Y-%m-%d")
    t0, t1 = f"{jour}T00:00:00", f"{jour}T23:59:59"
    th = f"{jour}T{heure_houle:02d}:00:00"
    print(f"Produit {p['label']} — {jour} — zone {bbox}")

    # --- Température / salinité --------------------------------------------
    if p.get("phy"):
        phy = _open(copernicusmarine, p["phy"], p["phy_vars"], bbox, t0, t1, zmax)
        T, S = phy["thetao"], phy["so"]
    else:
        T = _open(copernicusmarine, p["phy_t"], ["thetao"], bbox, t0, t1, zmax)["thetao"]
        S = _open(copernicusmarine, p["phy_s"], ["so"], bbox, t0, t1, zmax)["so"]
    T = T.isel(time=0).load()
    S = S.isel(time=0).load()

    # --- Bathymétrie (même grille que la physique) ---------------------------
    bathy = _bathymetrie(copernicusmarine, p["static"], bbox).load()
    bathy = bathy.interp(latitude=T.latitude, longitude=T.longitude, method="nearest")
    bathy = bathy.where(bathy > 0)

    # --- Houle ----------------------------------------------------------------
    wav = _open(copernicusmarine, p["wav"], WAV_VARS, bbox, th, th)
    wav = wav.isel(time=0).load()
    wav = wav.interp(latitude=T.latitude, longitude=T.longitude, method="linear")

    out = xr.Dataset(
        dict(
            deptho=bathy.drop_vars([c for c in bathy.coords if c not in ("latitude", "longitude")]),
            thetao=T.drop_vars("time", errors="ignore"),
            so=S.drop_vars("time", errors="ignore"),
            VHM0=wav["VHM0"].drop_vars("time", errors="ignore"),
            VTPK=wav["VTPK"].drop_vars("time", errors="ignore"),
            VMDR=wav["VMDR"].drop_vars("time", errors="ignore"),
        )
    )
    out.attrs.update(
        date=jour,
        heure_houle=f"{heure_houle:02d}:00 UTC",
        produit=p["label"],
        description=(f"Copernicus Marine {p['label']} — T/S moyenne du {jour}, "
                     f"houle à {heure_houle:02d}:00 UTC"),
        source="E.U. Copernicus Marine Service Information",
        bbox=str(bbox),
    )
    return out


def resume(ds):
    """Affiche quelques chiffres pour vérifier que tout s'est bien passé."""
    b = ds["deptho"].values
    print("\nRésumé")
    print(f"  grille        : {ds.sizes['latitude']} × {ds.sizes['longitude']} × {ds.sizes['depth']} niveaux")
    print(f"  profondeur    : {np.nanmin(b):.0f} → {np.nanmax(b):.0f} m "
          f"({np.isnan(b).mean() * 100:.0f} % de terre)")
    sst = ds["thetao"].isel(depth=0).values
    sss = ds["so"].isel(depth=0).values
    hs = ds["VHM0"].values
    print(f"  T surface     : {np.nanmin(sst):.1f} → {np.nanmax(sst):.1f} °C")
    print(f"  S surface     : {np.nanmin(sss):.2f} → {np.nanmax(sss):.2f} psu")
    print(f"  Hs            : {np.nanmin(hs):.1f} → {np.nanmax(hs):.1f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="AAAA-MM-JJ (défaut : il y a 2 jours)")
    ap.add_argument("--zone", choices=ZONES, default="bretagne")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"))
    ap.add_argument("--produit", choices=PRODUITS, default="ibi")
    ap.add_argument("--heure-houle", type=int, default=12, help="heure UTC de l'instantané de houle")
    ap.add_argument("--sortie", help="fichier NetCDF de sortie (défaut : data/<zone>_<date>.nc)")
    args = ap.parse_args()

    date = (dt.date.fromisoformat(args.date) if args.date
            else dt.date.today() - dt.timedelta(days=2))
    bbox = tuple(args.bbox) if args.bbox else ZONES[args.zone]
    nom = "perso" if args.bbox else args.zone
    sortie = Path(args.sortie or f"data/{nom}_{args.produit}_{date:%Y%m%d}.nc")
    sortie.parent.mkdir(parents=True, exist_ok=True)

    ds = telecharger(date, bbox, args.produit, args.heure_houle)
    resume(ds)
    enc = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(sortie, encoding=enc)
    print(f"\n✔ Fichier écrit : {sortie}  ({sortie.stat().st_size / 1e6:.1f} Mo)")
    print(f"  Aperçu : python scripts/apercu_donnees.py {sortie}")


if __name__ == "__main__":
    main()
