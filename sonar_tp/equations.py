"""
Équations affichées à côté de chaque figure : nom, formule, et ce que le code en fait.

Chaque entrée est du Markdown avec MathJax (les blocs $$ doivent être seuls sur leur ligne).
eq_box(*clés) construit l'encadré Dash.
"""
from __future__ import annotations

from dash import dcc, html

EQ = {
    "copernicus": r"""
**Données : Copernicus Marine, modèle IBI** (Iberia-Biscay-Ireland, grille de 0,027° ≈ 3 km).
Bathymétrie `deptho`, température `thetao`, salinité `so` (jour choisi), houle `VHM0` (Hs) et `VTPK` (période).
Entre deux points de grille : interpolation bilinéaire.
""",
    "mackenzie": r"""
**Célérité : équation de Mackenzie (1981)** · T en °C, S en psu, z en m, c en m/s

$$
\begin{aligned}
c ={}& 1448{,}96 + 4{,}591\,T - 5{,}304\cdot10^{-2}\,T^2 + 2{,}374\cdot10^{-4}\,T^3 \\
&+ 1{,}340\,(S-35) + 1{,}630\cdot10^{-2}\,z + 1{,}675\cdot10^{-7}\,z^2 \\
&- 1{,}025\cdot10^{-2}\,T(S-35) - 7{,}139\cdot10^{-13}\,T z^3
\end{aligned}
$$

Valable de 2 à 30 °C, 25 à 40 psu, 0 à 8 000 m (erreur ≈ 0,07 m/s). Ordre de grandeur :
+1 °C ≈ +3 à 4 m/s, +1 psu ≈ +1,3 m/s, +100 m ≈ +1,6 m/s.
""",
    "houle": r"""
**Houle : Hs et vent équivalent (Pierson-Moskowitz)**

$$
H_s \approx 0{,}21\,\frac{U^2}{g} \quad\Longrightarrow\quad U = \sqrt{\frac{g\,H_s}{0{,}21}}
$$

Le vent U sert au bruit ambiant (courbes de Wenz) ; Hs sert à la perte de réflexion en surface.
""",
    "longueur_houle": r"""
**Profil de la houle (eau profonde)** : longueur d'onde à partir de la période Tp

$$
\lambda = \frac{g\,T_p^2}{2\pi}
$$
""",
    "geometrie": r"""
**Géométrie** · relèvement = direction frégate → sous-marin (0° = nord, sens horaire) ;
gisement = relèvement − cap de la frégate ; aspect = angle entre le cap du sous-marin et la ligne de visée
(0° = dans l'axe, 90° = par le travers). Distances sur la sphère (rayon 6 371 km).
""",
    "phenomenes": r"""
**Les phénomènes de propagation, et ce que l'appli en fait**

| Phénomène | Ce que c'est | Dans l'appli |
| --- | --- | --- |
| Étalement géométrique (divergence) | L'énergie se répartit sur une surface de plus en plus grande : 20 log r (sphérique), 10 log r (cylindrique, guidée) | Compté par la densité de rayons dans chaque case |
| Réfraction | Les rayons se courbent vers l'eau la plus lente (Snell-Descartes) | Tracé de rayons ; crée les zones d'ombre |
| Absorption | L'eau transforme une part de l'énergie en chaleur, d'autant plus que la fréquence est haute | Francois-Garrison, α·r |
| Réflexion | Rebond en direction miroir sur la surface ou le fond | Coefficients de Rayleigh (fond) et d'Eckart (surface) |
| Diffusion | Énergie éparpillée par une surface rugueuse ; vers le sonar, c'est la réverbération | Perte au rebond (Eckart) ; réverbération dans le signal |
| Diffraction | L'onde contourne un obstacle ou pénètre un peu dans une zone d'ombre | **Non modélisée** (limite des rayons) : la zone d'ombre est trop « franche » |
| Interférences | Trajets qui arrivent ensemble s'ajoutent ou s'annulent (miroir de Lloyd) | **Pas dans TL** (somme incohérente) ; gérées dans l'estimation de profondeur |
""",
    "rayons": r"""
**Propagation : tracé de rayons** · phénomène : **réfraction** (équations de BELLHOP, intégration Runge-Kutta d'ordre 2)

$$
\frac{dr}{ds} = c\,\xi,\quad \frac{dz}{ds} = c\,\zeta,\quad
\frac{d\xi}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial r},\quad
\frac{d\zeta}{ds} = -\frac{1}{c^2}\frac{\partial c}{\partial z}
$$

Conséquence, **loi de Snell-Descartes** : $\cos\theta / c = \text{constante}$ le long d'un rayon,
qui se courbe donc toujours vers l'eau la plus lente.
""",
    "tl": r"""
**Perte de propagation TL** · phénomènes : **étalement géométrique** (divergence) + **absorption** + pertes aux rebonds (énergie incohérente : on compte les rayons dans chaque case)

$$
\mathrm{TL} = -10\log_{10}\frac{I}{I_0} + \alpha\,\frac{r}{1000},\qquad
\frac{I}{I_0} = \sum_{\text{rayons}} \frac{2H}{r\,\Delta r\,\Delta z}\,\prod |R|^2
$$

H : poids du rayon (ouverture angulaire), |R|² : pertes à chaque rebond, α : absorption (dB/km).
""",
    "absorption": r"""
**Absorption : Francois & Garrison (1982)** · phénomène : **absorption** (relaxations chimiques + viscosité) · f en kHz, α en dB/km

$$
\alpha = \underbrace{\frac{A_1P_1f_1f^2}{f_1^2+f^2}}_{\text{acide borique}}
+ \underbrace{\frac{A_2P_2f_2f^2}{f_2^2+f^2}}_{\text{sulfate de magnésium}}
+ \underbrace{A_3P_3f^2}_{\text{eau pure}}
$$

≈ 0,06 dB/km à 1 kHz, 0,5 dB/km à 7 kHz, 35 dB/km à 100 kHz.
""",
    "interfaces": r"""
**Rebonds** · phénomènes : **réflexion** (part renvoyée dans la direction miroir) et **diffusion** (part éparpillée par la rugosité, perdue pour le rayon)

Surface agitée (Kirchhoff/Eckart, σ = Hs/4) :

$$
|R_s|^2 = e^{-4k^2\sigma^2\sin^2\theta}
$$

Fond (Rayleigh, interface fluide/fluide), avec m = ρ₂/ρ₁ et n = c₁/c₂ :

$$
R_f = \frac{m\sin\theta - \sqrt{n^2-\cos^2\theta}}{m\sin\theta + \sqrt{n^2-\cos^2\theta}}
$$
""",
    "ombre": r"""
**Zone d'ombre** · conséquence de la **réfraction** : cases qu'aucun rayon n'atteint sans avoir touché le fond (lissage gaussien puis
fermeture morphologique pour gommer les trous dus au nombre fini de rayons).
""",
    "signal": r"""
**Impulsions et filtre adapté** · CW : $s(t)=e^{2\pi j f_0 t}$ ; LFM (chirp) : $s(t)=e^{2\pi j (f_0 t + \frac{B}{2T}t^2)}$

$$
y(t) = \int x(\tau)\,s^*(\tau - t)\,d\tau,\qquad
\text{gain} = 10\log_{10}(B\,T)\ \text{dB}
$$

Résolution en distance : $\delta r = cT/2$ (CW), $\delta r = c/2B$ (LFM, compression d'impulsion).
""",
    "cfar": r"""
**Détection CA-CFAR** (seuil adapté au bruit local, Pfa constante)

$$
\text{seuil} = \alpha\cdot\frac{1}{N}\sum_{i=1}^{N} x_i,\qquad \alpha = N\left(P_{fa}^{-1/N} - 1\right)
$$

N cases de référence de part et d'autre de la case testée, avec des cases de garde. Ici Pfa = 10⁻⁶.
""",
    "ppi": r"""
**Écran PPI** · une ligne par faisceau (relèvement), une colonne par case de distance $r = c\,t/2$.
Résolution transverse d'un faisceau : $R\cdot\theta_{3\,\text{dB}}$ (≈ 700 m à 4 km pour 10°).
Version traitée : chaque case est divisée par la moyenne du bruit des cases voisines (normalisation CFAR).
""",
    "sonar_eq": r"""
**Équation du sonar actif** (tout en dB)

$$
SE = SL - 2\,TL + TS - (NL - DI) - DT
$$

$$
DI = 10\log_{10}\frac{41\,253}{\theta_h\,\theta_v},\qquad TS = 10 + 15\,|\sin(\text{aspect})|
$$
""",
    "wenz": r"""
**Bruit ambiant : courbes de Wenz** (forme de Coates, 1990) · f en kHz, U en m/s

$$
NL = 10\log_{10}\sum 10^{N_i/10}:\quad
\begin{cases}
N_{\text{turb}} = 17 - 30\log f\\
N_{\text{trafic}} = 40 + 20(s-0{,}5) + 26\log f - 60\log(f+0{,}03)\\
N_{\text{vent}} = 50 + 7{,}5\sqrt{U} + 20\log f - 40\log(f+0{,}4)\\
N_{\text{therm}} = -15 + 20\log f
\end{cases}
$$
""",
    "albersheim": r"""
**Seuil de détection : formule d'Albersheim** · $A=\ln(0{,}62/P_{fa})$, $B=\ln\frac{P_d}{1-P_d}$

$$
DT = -5\log_{10}N + \left(6{,}2 + \frac{4{,}54}{\sqrt{N+0{,}44}}\right)\log_{10}\left(A + 0{,}12AB + 1{,}7B\right)
$$
""",
    "arrivees": r"""
**Instants d'arrivée** · chaque écho = trajet aller + trajet retour (rayons propres) :
$t = t_{\text{aller}} + t_{\text{retour}}$, distance apparente $r = c\,t/2$ avec c = 1 500 m/s.
Un trajet qui rebondit est plus long : son écho paraît plus loin.
""",
    "sas": r"""
**SAS : antenne synthétique** · antenne physique D, un ping tous les D/2

$$
L_{sa} = \frac{\lambda R}{D},\qquad \delta x = \frac{D}{2}\ \text{(indépendant de R)},\qquad
\text{gain} \approx 10\log_{10}N_{\text{pings}}
$$

**Rétroprojection** (*backprojection*) : pour chaque pixel, somme en phase des pings

$$
I(x,\rho) = \sum_k w_k\, d_k\big(R_k(x,\rho)\big)\, e^{\,4\pi j R_k(x,\rho)/\lambda}
$$
""",
    "interfero": r"""
**Profondeur : formation de voies en site** · antenne verticale de M hydrophones espacés de d = λ/2 (hauteur ≈ 6 m)

$$
P(\theta) = \frac{\mathbf{a}^H(\theta)\,\mathbf{R}\,\mathbf{a}(\theta)}{M^2},\qquad
a_m(\theta) = e^{\,j\,2\pi\, m\, d\,\sin\theta/\lambda},\qquad
\mathbf{R} = \mathbb{E}\left[\mathbf{x}\,\mathbf{x}^H\right]
$$

$$
z = z_{\text{sonar}} + R\tan\theta
$$

Un pic par trajet : direct (dans l'eau), reflet en surface (au-dessus), reflet sur le fond (en dessous).
On garde le pic le plus fort situé dans l'eau. Résolution en site ≈ λ / hauteur de l'antenne.
""",
    "ia": r"""
**Chaîne IA** · ① CFAR sur l'écran : seuil pour Pfa = 10⁻⁵ par case
$T = \ln(k/P_{fa})$ (maximum de k échantillons de bruit). ② CNN sur chaque vignette :

$$
P(\text{classe}\ i) = \frac{e^{z_i}}{\sum_j e^{z_j}}\ \ \text{(softmax)},\qquad
\mathcal{L} = -\log P(\text{vraie classe})\ \ \text{(entropie croisée)}
$$

Décision « sous-marin » si P(sous-marin) dépasse le seuil de Neyman-Pearson (ci-dessous).
""",
    "waterfall": r"""
**Écran waterfall (cascade)** · une ligne par ping, empilées dans le temps

$$
\text{PRI} = \frac{2R}{c},\qquad \dot{\theta} = \frac{v_\perp}{R},\qquad \dot{r} = v_r
$$

PRI : intervalle entre deux pings (on attend le retour de la portée maximale R). Un sous-marin à la vitesse v
se déplace de v·PRI entre deux lignes : sa composante perpendiculaire v⊥ fait tourner son relèvement de v⊥/R
(rad/s), sa composante radiale v_r change sa distance. D'où une trace oblique ; une épave immobile trace une
verticale ; un banc dérive lentement et scintille. On juge sur la trace, pas sur un seul ping
(intégration sur plusieurs pings, *track-before-detect*).
""",
    "waterfall_passif": r"""
**Waterfall passif (BTR)** · équation du sonar passif et détecteur d'énergie

$$
\text{RSB} = SL - TL - (NL + 10\log_{10}B - DI)\qquad d = \text{RSB}_{\text{lin}}\,\sqrt{B\,T}
$$

SL : bruit rayonné par la source (dB re 1 µPa @ 1 m, dans la bande B) ; TL : pertes aller seulement (pas d'aller-retour,
c'est le grand avantage du passif) ; NL : bruit ambiant (Wenz) ; DI : gain d'antenne. Chaque ligne intègre l'énergie
pendant T : un bruit 30 fois plus faible que le bruit ambiant reste visible si √(BT) est grand (ici B = 500 Hz, T = 2 s,
√(BT) ≈ 32). Le passif donne le relèvement, pas la distance : on l'estime par l'analyse du mouvement du but
(TMA, *target motion analysis*) en suivant la trace pendant que le porteur manœuvre.
""",
    "neyman_pearson": r"""
**Décision : critère de Neyman-Pearson** · on fixe le taux de fausses alarmes toléré, puis on détecte le plus possible

$$
\text{« sous-marin » si } P(\text{sous-marin}) \ge \eta,\qquad
\eta \text{ tel que } P_{fa} = P\big(P(\text{sous-marin}) \ge \eta \mid \text{pas de sous-marin}\big) = 5\ \%\ \text{ou}\ 1\ \%
$$

η est lu sur le jeu de test : la valeur que ne dépassent que 5 % (ou 1 %) des épaves, bancs et bruits.
Le lemme de Neyman-Pearson montre que seuiller ainsi une statistique de vraisemblance maximise P_d à P_fa fixée.
Un candidat peut donc être déclaré « sous-marin » alors qu'une autre classe est plus probable : en lutte
anti-sous-marine, une non-détection coûte plus cher qu'une fausse alerte.
""",
    "mines_echo": r"""
**Niveau reçu du fond : équation du sonar (réverbération)** · par pixel de 10 cm × 10 cm

$$
EL = SL - 2\,TL + 10\log_{10}\sigma + 10\log_{10}A,\qquad TL = 20\log_{10} r + \alpha\,r
$$

**Rétrodiffusion : loi de Lambert** · i = angle entre le rayon et la normale du fond

$$
\sigma = \mu\cos^2 i \quad(+\ \text{reflet spéculaire } \propto \cos^{20} i \text{ pour une mine métallique})
$$

SL = 210 dB (niveau émis), A = aire du pixel, μ = rétrodiffusion du fond (sable, roche…), α : absorption
(Francois-Garrison, ci-dessous). Puis chatoiement (*speckle*) : intensité × loi exponentielle, et bruit.
""",
    "mines_res": r"""
**Résolution** · D longueur de l'antenne, λ = c/f, B bande du signal

$$
\delta r = \frac{c}{2B}\ \ \text{(en distance)},\qquad
\delta x_{\text{latéral}} = \frac{r\,\lambda}{D}\ \ \text{contre}\ \ \delta x_{\text{SAS}} = \frac{D}{2}\ \ \text{(le long de la route)}
$$

**SAS** (*Synthetic Aperture Sonar*, sonar à synthèse d'ouverture) : on additionne de façon cohérente les
pings successifs pour simuler une antenne de plusieurs mètres ; la résolution ne dépend plus de la distance.
**Latéral classique** (*side-scan sonar*) : un seul ping par ligne ; le faisceau s'élargit avec la distance.
""",
    "mines_tvg": r"""
**Traitement : TVG puis normalisation par le fond**

$$
I_{\text{traité}}(x, r) = \underbrace{I_{\text{brut}} + 40\log_{10} r + 2\,\alpha\,r}_{\text{TVG (time-varying gain)}}
\;-\;\text{médiane}_{\text{voisinage}}(\cdot)
$$

On rend le gain perdu en propagation, puis on soustrait le niveau médian local du fond : 0 dB = fond
moyen, reflet > 0, ombre ≪ 0.

**Moyennage de N pings** (*multi-look*) : $\sigma_I/\langle I\rangle = 1/\sqrt{N}$ (le chatoiement diminue).
""",
    "mines_shadow": r"""
**Ombre portée : test de visibilité, puis hauteur de l'objet** · H altitude du drone, y distance au sol

$$
\text{point en ombre si}\ \ \frac{h(y) - H}{y} < \max_{y' < y}\frac{h(y') - H}{y'},\qquad
h_{\text{objet}} = H\,\frac{L_{\text{ombre}}}{y + L_{\text{ombre}}}
$$

Détection : pixels < −8 dB (sous le fond) regroupés en composantes connexes ; L = longueur médiane de
l'ombre en distance.
""",
    "mines_rules": r"""
**Règles d'expert** (référence) : une mine est déclarée si les 4 critères sont vrais ; 3 sur 4 = « à vérifier »

$$
0{,}35 \le h \le 0{,}65\ \text{m},\quad \text{étendue} \le 2{,}6\ \text{m},\quad
\text{irrégularité} = \frac{\overline{|\Delta^2 L|}}{\overline{L}} \le 0{,}30,\quad \text{reflet} \ge 6\ \text{dB}
$$

**Plusieurs vues** : on regroupe les détections des passes par position, puis hauteur = médiane,
étendue = minimum, reflet = maximum (fusion des caractéristiques).
""",
    "mines_cnn": r"""
**CNN** (*Convolutional Neural Network*, réseau de neurones convolutif) · vignette 64 × 96 (reflet + ombre)
et les 6 mesures ci-dessus

$$
p(\text{mine}) = \sigma(z) = \frac{1}{1 + e^{-z}},\qquad
\mathcal{L} = -\big[w\,y\log p + (1 - y)\log(1 - p)\big]
$$

z : sortie du réseau ; w = poids des mines (rares) dans l'entropie croisée binaire. Plusieurs vues : on
moyenne p sur les passes. p ≥ 0,5 : type mine ; 0,25 à 0,5 : à vérifier.
Évaluation : AUC (aire sous la courbe COR) et taux de détection à nombre de fausses alarmes égal aux règles.
""",
    "mines_audio": r"""
**Son d'un ping** · le fond à la distance oblique r répond à l'instant

$$
t = \frac{2r}{c},\qquad r = \sqrt{y^2 + H^2}
$$

$$
\text{PRI} = \frac{2\,r_{\max}}{c}
$$

PRI : période de répétition (*pulse repetition interval*) ; un ping ne peut partir qu'après le retour du
précédent. Transposition : 100-400 kHz → 1,5 kHz ; ralenti ×3.
""",
    "audio": r"""
**Son** · le signal reçu est ramené vers une fréquence audible (transposition), son enveloppe est compressée
pour que l'écho, bien plus faible que l'émission, reste audible sans saturer.
""",
}

# figures / onglets -> équations
TAB_EQ = {
    "signal": ("signal", "cfar"),
    "ppi": ("ppi", "signal", "cfar"),
    "waterfall": ("waterfall_passif", "waterfall", "wenz"),
    "sas": ("sas", "interfero"),
    "budget": ("sonar_eq", "wenz", "albersheim"),
    "depth": ("tl", "absorption"),
    "paths": ("arrivees",),
    "compare": ("tl",),
    "ia": ("ia", "neyman_pearson", "sas", "interfero"),
}
LAYER_EQ = {"bathy": ("copernicus",), "T": ("copernicus",), "S": ("copernicus",), "c": ("mackenzie",),
            "hs": ("copernicus", "houle")}


def eq_box(*keys, title="📐 Équations de cette figure"):
    keys = [k for k in keys if k in EQ]
    if not keys:
        return html.Div()
    return html.Div(className="eq-box", children=[
        html.Div(title, className="eq-title"),
        *[dcc.Markdown(EQ[k], mathjax=True, className="eq-item") for k in keys],
    ])
