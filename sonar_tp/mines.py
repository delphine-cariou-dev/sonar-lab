"""
Chasse aux mines : un drone sous-marin (AUV) survole le fond et image sur le côté avec un sonar
haute fréquence (SAS ou sonar latéral classique). On cherche les objets « type mine » posés sur le fond.

Chaîne simulée, de la physique à la décision :
  1. Fond : carte de hauteurs à 10 cm (sable, rides de sable, roches, ou relief réel Litto3D).
  2. Objets : mines (cylindre couché, mine tronconique) et leurres (rochers), ajoutés au relief.
  3. Rétrodiffusion : loi de Lambert, I = μ·cos²(i), i = angle entre le rayon et la normale locale ;
     les faces tournées vers le sonar brillent, les objets métalliques ont un reflet spéculaire.
  4. Ombre : un point est caché si un point plus proche, plus haut, coupe la ligne de visée.
     La longueur de l'ombre donne la hauteur de l'objet : h = H · L_ombre / (y + L_ombre).
  5. Propagation : TL = 40·log10(r) + 2·α·r (aller-retour), puis bruit et chatoiement (speckle).
  6. Image brute (le niveau chute avec la distance), puis traitée : correction TVG + normalisation.
  7. Détection (reflet fort) + mesure de l'ombre -> hauteur, longueur, régularité -> classification.

Hypothèses : fond plat en moyenne (le relief ne sert qu'aux reflets et aux ombres), propagation en
ligne droite (portée courte, haute fréquence), image en distance au sol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from .physics import absorption_francois_garrison

C = 1500.0
PIX = 0.10                      # pixel (m)
X_LEN = 60.0                    # longueur de route imagée (m)
Y0, Y1 = 8.0, 108.0             # bande imagée en distance au sol (m)
ROOT = Path(__file__).resolve().parents[1]

SEABEDS = {"sable": "Sable fin", "rides": "Rides de sable", "roches": "Fond rocheux", "litto3d": "Relief réel Litto3D"}
KINDS = {"cyl": "mine cylindrique", "cone": "mine tronconique", "rock": "rocher"}


# ---------------------------------------------------------------------------
# 1-2. Fond et objets
# ---------------------------------------------------------------------------
def _random_field(shape, corr_m, sigma, rng):
    """Champ aléatoire gaussien corrélé (filtrage d'un bruit blanc dans le domaine de Fourier)."""
    w = rng.standard_normal(shape)
    f = ndimage.gaussian_filter(w, corr_m / PIX)
    return f / (f.std() + 1e-12) * sigma


def litto3d_files():
    return sorted((ROOT / "data" / "litto3d").glob("*.asc"))


def load_litto3d(rng):
    """Une fenêtre de 60 m × 100 m tirée dans une dalle Litto3D (.asc, 1 m), relief centré, rééchantillonné à 10 cm."""
    files = litto3d_files()
    if not files:
        return None, "Aucun fichier Litto3D dans data/litto3d/ : fond synthétique utilisé."
    f = files[int(rng.integers(len(files)))]
    head = {}
    with open(f, encoding="latin-1") as fh:
        for _ in range(6):
            k, v = fh.readline().split()[:2]
            head[k.lower()] = float(v)
    z = np.loadtxt(f, skiprows=6)
    nd = head.get("nodata_value", -99999.0)
    cell = head.get("cellsize", 1.0)
    ny, nx = int(Y1 - Y0) // int(cell), int(X_LEN) // int(cell)
    for _ in range(200):                              # fenêtre sans trou, sous l'eau
        i, j = rng.integers(0, z.shape[0] - nx), rng.integers(0, z.shape[1] - ny)
        w = z[i:i + nx, j:j + ny]
        if np.all(w != nd) and np.all(w < -2):
            rel = w - w.mean()
            yy, xx = np.mgrid[0:rel.shape[0], 0:rel.shape[1]]
            A = np.c_[xx.ravel(), yy.ravel(), np.ones(rel.size)]
            rel = rel - (A @ np.linalg.lstsq(A, rel.ravel(), rcond=None)[0]).reshape(rel.shape)   # retire la pente
            return ndimage.zoom(rel, cell / PIX, order=1), f"{f.name} · profondeur moyenne {-w.mean():.0f} m"
    return None, f"{f.name} : pas de fenêtre sous l'eau sans trou ; fond synthétique utilisé."


def make_seabed(kind, rng):
    nx, ny = int(X_LEN / PIX), int((Y1 - Y0) / PIX)
    h = _random_field((nx, ny), 0.3, 0.01, rng)                      # rugosité fine (1 cm)
    mu = np.full((nx, ny), 10 ** (-27 / 10))                         # sable : -27 dB (Lambert)
    note = ""
    if kind == "rides":
        phi = rng.uniform(0, np.pi)
        lam = rng.uniform(0.6, 1.2)
        x, y = np.meshgrid(np.arange(nx) * PIX, np.arange(ny) * PIX, indexing="ij")
        h = h + 0.04 * np.sin(2 * np.pi * (x * np.cos(phi) + y * np.sin(phi)) / lam)
        note = f"rides de {lam:.1f} m"
    elif kind == "roches":
        rough = _random_field((nx, ny), 1.5, 0.35, rng) + _random_field((nx, ny), 0.4, 0.08, rng)
        h = h + np.clip(rough, 0, None)
        mu = np.where(rough > 0.1, 10 ** (-20 / 10), mu)
        note = "affleurements rocheux"
    elif kind == "litto3d":
        rel, note = load_litto3d(rng)
        if rel is not None:
            rel = rel[:nx, :ny]
            pad = ((0, nx - rel.shape[0]), (0, ny - rel.shape[1]))
            h = h + np.pad(rel, pad, mode="edge")
    return h, mu, note


def place_objects(n_mines, n_rocks, rng):
    objs = []
    for k in range(n_mines + n_rocks):
        for _ in range(100):
            x, y = rng.uniform(5, X_LEN - 5), rng.uniform(Y0 + 10, Y1 - 15)
            if all(np.hypot(x - o["x"], y - o["y"]) > 7 for o in objs):
                break
        if k < n_mines:
            kind = str(rng.choice(["cyl", "cone"]))
        else:
            kind = "rock"
        objs.append(dict(kind=kind, x=x, y=y, angle=rng.uniform(0, np.pi),
                         size=rng.uniform(0.6, 2.2) if kind == "rock" else (2.0 if kind == "cyl" else 1.0),
                         height=rng.uniform(0.3, 1.1) if kind == "rock" else (0.53 if kind == "cyl" else 0.6)))
    return objs


def add_objects(h, mu, objs, rng):
    nx, ny = h.shape
    X, Y = np.meshgrid(np.arange(nx) * PIX, Y0 + np.arange(ny) * PIX, indexing="ij")
    spec = np.zeros_like(h)                                          # objets métalliques (reflet spéculaire)
    for o in objs:
        u = (X - o["x"]) * np.cos(o["angle"]) + (Y - o["y"]) * np.sin(o["angle"])
        v = -(X - o["x"]) * np.sin(o["angle"]) + (Y - o["y"]) * np.cos(o["angle"])
        if o["kind"] == "cyl":                                       # cylindre couché : L = 2 m, diamètre 0,53 m
            R = o["height"] / 2
            m = (np.abs(u) < o["size"] / 2) & (np.abs(v) < R)
            z = np.where(m, R + np.sqrt(np.clip(R ** 2 - v ** 2, 0, None)), 0)
        elif o["kind"] == "cone":                                    # mine tronconique : base 1 m, sommet 0,5 m
            rho = np.hypot(u, v)
            z = o["height"] * np.clip((0.5 - rho) / 0.25, 0, 1)
            m = z > 0
        else:                                                        # rocher : ellipsoïde bosselé, irrégulier
            a, b = o["size"] / 2, o["size"] / 2 * rng.uniform(0.5, 1.0)
            q = 1 - (u / a) ** 2 - (v / b) ** 2 + 0.25 * _random_field(h.shape, 0.25, 1.0, rng)
            z = o["height"] * np.sqrt(np.clip(q, 0, None))
            m = z > 0.02
        h = np.maximum(h, np.where(m, h + z, h))
        if o["kind"] == "rock":
            mu = np.where(m, 10 ** (-18 / 10), mu)
        else:
            spec = np.maximum(spec, m.astype(float))
    return h, mu, spec


# ---------------------------------------------------------------------------
# 3-6. Image sonar
# ---------------------------------------------------------------------------
def render(h, mu, spec, altitude, f_khz, bandwidth_khz, sas, rng, sl_db=210.0, nl_db=50.0, looks=1):
    """Image sonar latérale du fond. Renvoie dict(raw_db, proc_db, shadow, info)."""
    nx, ny = h.shape
    y = Y0 + np.arange(ny) * PIX
    dz = altitude - h                                                # hauteur du sonar au-dessus de chaque point
    r = np.hypot(y[None, :], dz)
    # 3. Lambert : angle entre la direction d'arrivée et la normale locale
    hy = np.gradient(h, PIX, axis=1)
    hx = np.gradient(h, PIX, axis=0)
    nrm = np.sqrt(1 + hx ** 2 + hy ** 2)
    cos_i = np.clip((dz + y[None, :] * hy) / (r * nrm), 0, 1)       # -d·n, d = (0, y, h - H)/r
    sigma = mu * cos_i ** 2 + spec * 10 ** (-8 / 10) * cos_i ** 20   # Lambert + reflet métallique
    # 4. Ombre : visible si sa pente de visée (h - H)/y dépasse celle de tous les points plus proches
    s = (h - altitude) / y[None, :]
    shadow = s < np.maximum.accumulate(s, axis=1) - 1e-6
    sigma = np.where(shadow, 0.0, sigma)
    # 5. Propagation aller-retour, chatoiement, bruit
    alpha = absorption_francois_garrison(f_khz * 1000.0, 10.0, 35.0, 20.0)   # dB/km (fréquence en Hz)
    tl = 40 * np.log10(r) + 2 * alpha * r / 1000
    px_area_db = 10 * np.log10(PIX * PIX)
    el = sl_db - tl + 10 * np.log10(np.maximum(sigma, 1e-12)) + px_area_db
    # Chatoiement (speckle) : chaque ping tire une intensité exponentielle (écart-type = moyenne). Moyenner N pings
    # décorrélés (multi-vues, *multi-look*) divise l'écart-type relatif par √N, sans changer le niveau moyen.
    looks = max(int(looks), 1)
    inten = np.zeros_like(el)
    for _ in range(looks):
        inten += 10 ** (el / 10) * rng.exponential(1.0, el.shape) + 10 ** (nl_db / 10) * rng.exponential(1.0, el.shape)
    inten /= looks
    # résolution : SAS = D/2 partout ; sonar latéral classique = r·λ/D (se dégrade avec la distance)
    lam = C / (f_khz * 1000)
    D = 0.5 if sas else 1.0
    res_r = C / (2 * bandwidth_khz * 1000)
    res_x = np.full(ny, D / 2) if sas else y * lam / D
    out = np.empty_like(inten)
    for j0 in range(0, ny, 50):                                     # flou le long de la route, par blocs de distance
        sx = max(res_x[min(j0 + 25, ny - 1)] / PIX / 2.355, 0.01)
        out[:, j0:j0 + 50] = ndimage.gaussian_filter1d(inten[:, j0:j0 + 50], sx, axis=0)
    out = ndimage.gaussian_filter1d(out, max(res_r / PIX / 2.355, 0.01), axis=1)
    raw_db = 10 * np.log10(out)
    # 6. Traitement : TVG (on rajoute la perte de propagation) puis normalisation par le fond
    tvg = raw_db + 40 * np.log10(y)[None, :] + 2 * alpha * y[None, :] / 1000
    ref = ndimage.median_filter(tvg[::4, ::4], size=(15, 15))
    ref = ndimage.zoom(ref, (nx / ref.shape[0], ny / ref.shape[1]), order=1)[:nx, :ny]
    proc_db = tvg - ref
    info = dict(looks=looks, alpha=alpha, res_r=res_r, res_x_near=float(res_x[0]), res_x_far=float(res_x[-1]), lam=lam, D=D,
                snr_far=float(np.median(el[:, -50:][~shadow[:, -50:]]) - nl_db))
    return dict(raw_db=raw_db, proc_db=proc_db, shadow=shadow, info=info)


# ---------------------------------------------------------------------------
# 7. Détection, mesure de l'ombre, classification
# ---------------------------------------------------------------------------
def detect(proc_db, altitude, thr_shadow_db=-8.0, min_area=0.25, max_cands=40):
    """Détection par l'OMBRE, comme le font la plupart des chaînes de chasse aux mines : un objet posé
    laisse une zone sombre derrière lui (côté opposé au sonar), dont la longueur donne la hauteur.
    Pour chaque ombre : longueur (en distance), étendue le long de la route, reflet juste devant."""
    sm = ndimage.uniform_filter(proc_db, 3)
    lab, n = ndimage.label(ndimage.binary_opening(sm < thr_shadow_db, iterations=1))
    cands = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k
        area = m.sum() * PIX * PIX
        if area < min_area:
            continue
        ii, jj = np.nonzero(m)
        rows = ii + sl[0].start
        lengths, starts = [], []
        for i in np.unique(rows):
            js = jj[rows == i] + sl[1].start
            lengths.append((js.max() - js.min() + 1) * PIX)
            starts.append(js.min())
        lengths = np.array(lengths)
        Ls = float(np.median(lengths))
        j0 = int(np.median(starts))
        y_top = Y0 + j0 * PIX                                     # bord avant de l'ombre = sommet de l'objet
        height = altitude * Ls / (y_top + Ls)                     # hauteur par l'ombre
        if height < 0.15:                                         # ombre de rides ou de rugosité : pas un objet
            continue
        along = (rows.max() - rows.min() + 1) * PIX               # étendue le long de la route
        r0, r1 = rows.min(), rows.max() + 1
        front = sm[r0:r1, max(j0 - int(3 / PIX), 0):j0]           # reflet : 3 m devant l'ombre
        peak = float(front.max()) if front.size else 0.0
        # irrégularité du contour de l'ombre : variations brusques d'une ligne à l'autre (une forme usinée
        # donne un contour lisse, un rocher un contour déchiqueté)
        irregular = float(np.mean(np.abs(np.diff(lengths, 2))) / (np.mean(lengths) + 1e-6)) if len(lengths) > 3 else 1.0
        cands.append(dict(x=float((r0 + r1) / 2 * PIX), y=float(y_top - 0.5), area=float(area), length=float(along),
                          shadow=Ls, height=float(height), irregularity=irregular, peak=peak))
    cands.sort(key=lambda c: -c["area"])
    cands = cands[:max_cands]
    cands.sort(key=lambda c: (c["x"], c["y"]))                     # dans l'ordre du levé
    return cands


def classify(c):
    """Règles d'expert (référence avant un CNN) : une mine est un objet de 0,35 à 0,65 m de haut, compact
    (≤ 2,6 m le long de la route), avec une ombre régulière et un reflet net devant ; un rocher a une ombre
    irrégulière ou une taille hors gabarit."""
    reasons = []
    ok_h = 0.35 <= c["height"] <= 0.65
    ok_l = c["length"] <= 2.6
    ok_r = c["irregularity"] <= 0.30
    reasons.append(f"hauteur {c['height']:.2f} m " + ("✓" if ok_h else "✗"))
    reasons.append(f"étendue {c['length']:.1f} m " + ("✓" if ok_l else "✗"))
    reasons.append(f"ombre {'régulière' if ok_r else 'irrégulière'} " + ("✓" if ok_r else "✗"))
    ok_p = c["peak"] >= 6.0
    reasons.append(f"reflet {c['peak']:+.0f} dB " + ("✓" if ok_p else "✗"))
    score = ok_h + ok_l + ok_r + ok_p
    label = "objet type mine" if score == 4 else ("à vérifier" if score == 3 else "fond / rocher")
    return label, reasons


def associate(c, objs, tol=2.0):
    best = min(objs, key=lambda o: np.hypot(o["x"] - c["x"], o["y"] - c["y"]), default=None)
    if best is not None and np.hypot(best["x"] - c["x"], best["y"] - c["y"]) < tol + best["size"] / 2:
        return best
    return None


# ---------------------------------------------------------------------------
# 8. Vignettes pour le classifieur appris (CNN)
# ---------------------------------------------------------------------------
SNIP_X, SNIP_Y = 64, 96          # 6,4 m le long de la route × 9,6 m en distance, pixels de 10 cm
N_FEAT = 6


def snippet(proc_db, c):
    """Vignette centrée sur une détection : 2,5 m devant le haut de l'ombre (le reflet) et 7,1 m derrière
    (l'ombre). Valeurs ramenées à [-1, 1] (±15 dB autour du fond) ; hors image = -1."""
    nx, ny = proc_db.shape
    i0 = int(round(c["x"] / PIX)) - SNIP_X // 2
    j0 = int(round((c["y"] - Y0) / PIX)) - 25
    out = np.full((SNIP_X, SNIP_Y), -15.0, np.float32)
    a0, a1 = max(i0, 0), min(i0 + SNIP_X, nx)
    b0, b1 = max(j0, 0), min(j0 + SNIP_Y, ny)
    if a1 > a0 and b1 > b0:
        out[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = proc_db[a0:a1, b0:b1]
    return np.clip(out, -15, 15) / 15


def features(c, altitude):
    """Mesures de la chaîne classique, données aussi au CNN (fusion tardive)."""
    return np.array([c["height"], c["length"] / 3, min(c["irregularity"], 2.0), c["peak"] / 20,
                     c["y"] / 100, altitude / 20], np.float32)


VIEWS = {1: (0,), 2: (0, 2), 4: (0, 1, 2, 3)}
VIEW_NAMES = {0: "passe 1 · drone à l'ouest, cap nord", 1: "passe 3 · drone au sud, cap est",
              2: "passe 2 · drone à l'est, cap sud", 3: "passe 4 · drone au nord, cap ouest"}


def cnn_label(p):
    return "objet type mine" if p >= 0.5 else ("à vérifier" if p >= 0.25 else "fond / rocher")


def _fuse(per_view, objs, tol=1.5):
    """Fusion multi-vues au niveau des caractéristiques (*feature-level fusion*) : on regroupe les détections
    des différentes passes qui tombent au même endroit du fond, puis on combine leurs mesures :
    hauteur = médiane (l'ombre la mesure à chaque passe), étendue = minimum (un cylindre vu par le bout est
    court, un rocher massif reste large), irrégularité = médiane, reflet = maximum (la meilleure incidence)."""
    pts = [(v, c) for v, cs in per_view for c in cs]
    groups = []
    for v, c in sorted(pts, key=lambda t: -t[1]["area"]):
        for g in groups:
            if np.hypot(g["x"] - c["wx"], g["y"] - c["wy"]) < tol + 1.0 and v not in g["views"]:
                g["members"].append(c); g["views"].append(v)
                g["x"] = float(np.mean([m["wx"] for m in g["members"]])); g["y"] = float(np.mean([m["wy"] for m in g["members"]]))
                break
        else:
            groups.append(dict(x=c["wx"], y=c["wy"], members=[c], views=[v]))
    fused = []
    for g in groups:
        ms = g["members"]
        f = dict(x=g["x"], y=g["y"], views=sorted(g["views"]), n_views=len(ms), members=ms,
                 height=float(np.median([m["height"] for m in ms])), length=float(min(m["length"] for m in ms)),
                 irregularity=float(np.median([m["irregularity"] for m in ms])), peak=float(max(m["peak"] for m in ms)),
                 area=float(max(m["area"] for m in ms)))
        best = max(ms, key=lambda m: m["area"])
        f["snip"], f["snip_view"] = best.get("snip"), best.get("view", 0)
        f["label"], f["reasons"] = classify(f)
        if all("p" in m for m in ms):                              # fusion des décisions du CNN : moyenne
            f["p"] = float(np.mean([m["p"] for m in ms]))
            f["label_rules"] = f["label"]
            f["label"] = cnn_label(f["p"])
        t = associate(f, objs)
        f["truth"] = KINDS[t["kind"]] if t else "fond"
        if t is not None:
            t["found"] = True
        fused.append(f)
    fused.sort(key=lambda c: (c["x"], c["y"]))
    return fused


def apply_classifier(sv, clf):
    """Deuxième étage, après la détection et les règles : le CNN donne p(mine) pour chaque détection de
    chaque passe (vignette + mesures), on moyenne sur les passes et on remplace la décision des règles."""
    for v in sv["views"]:
        cs = v["cands"]
        if cs:
            p = clf(np.stack([c["snip"] for c in cs]), np.stack([features(c, sv["altitude"]) for c in cs]))
            for c, pk in zip(cs, p):
                c["p"] = float(pk)
    for f in sv["cands"]:
        f["p"] = float(np.mean([m["p"] for m in f["members"]]))
        f["label_rules"] = f.get("label_rules", f["label"])
        f["label"] = cnn_label(f["p"])
    sv["ia"] = True
    return sv


def survey(seabed="rides", n_mines=3, n_rocks=4, altitude=15.0, f_khz=100.0, bandwidth_khz=30.0, sas=True,
           seed=0, looks=1, n_views=1, clf=None):
    """Un levé complet : fond + objets -> une image par passe -> détections par passe -> fusion -> vérité.
    Plusieurs vues (*multi-aspect*) : le même carré de fond est imagé depuis 2 côtés opposés (2 vues) ou depuis
    les 4 points cardinaux (4 vues) ; pour les passes est-ouest la bande imagée ne fait que 60 m de large."""
    rng = np.random.default_rng(seed)
    h, mu, note = make_seabed(seabed, rng)
    objs = place_objects(n_mines, n_rocks, rng)
    h, mu, spec = add_objects(h, mu, objs, rng)
    I, J = np.indices(h.shape)
    views, per_view = [], []
    for k in VIEWS.get(int(n_views), (0,)):
        rot = lambda a: np.ascontiguousarray(np.rot90(a, k))
        img = render(rot(h), rot(mu), rot(spec), altitude, f_khz, bandwidth_khz, sas, rng, looks=looks)
        cands = detect(img["proc_db"], altitude)
        Ik, Jk = rot(I), rot(J)
        for c in cands:                                            # repère de la passe -> repère du fond
            i = int(np.clip(round(c["x"] / PIX), 0, Ik.shape[0] - 1)); j = int(np.clip(round((c["y"] - Y0) / PIX), 0, Ik.shape[1] - 1))
            c["wx"], c["wy"] = float(Ik[i, j] * PIX), float(Y0 + Jk[i, j] * PIX)
            c["label"], c["reasons"] = classify(c)
            c["view"] = k
        for c in cands:
            c["snip"] = snippet(img["proc_db"], c)                 # vignette reflet + ombre (vue par l'IA)
        if clf is not None and cands:                              # CNN : probabilité « mine » par passe
            p = clf(np.stack([snippet(img["proc_db"], c) for c in cands]),
                    np.stack([features(c, altitude) for c in cands]))
            for c, pk in zip(cands, p):
                c["p"] = float(pk)
        nx, ny = Ik.shape
        a = np.array([Ik[0, 0] * PIX, Y0 + Jk[0, 0] * PIX])           # route du drone (repère du fond) :
        b = np.array([Ik[-1, 0] * PIX, Y0 + Jk[-1, 0] * PIX])         # bord proche de la passe, décalé de Y0
        mid = (a + b) / 2 - np.array([X_LEN / 2, (Y0 + Y1) / 2])
        nrm = mid / np.linalg.norm(mid)
        views.append(dict(k=k, name=VIEW_NAMES[k], img=img, cands=cands, track=(a + nrm * Y0, b + nrm * Y0),
                          x=np.arange(nx) * PIX, y=Y0 + np.arange(ny) * PIX))
        per_view.append((k, cands))
    cands = _fuse(per_view, objs)
    for o in objs:
        o["true_height"] = o["height"]
    v0 = views[0]
    return dict(img=v0["img"], cands=cands, objs=objs, note=note, altitude=altitude, f_khz=f_khz, sas=sas,
                relief=h[::4, ::4], relief_x=np.arange(0, h.shape[0], 4) * PIX,
                relief_y=Y0 + np.arange(0, h.shape[1], 4) * PIX,
                looks=looks, n_views=len(views), views=views, x=v0["x"], y=v0["y"])
