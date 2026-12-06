"""
===============================================================================
 Visualisation de la foret : page web interactive (HTML + SVG + un peu de
 JavaScript), sans aucune bibliotheque externe
===============================================================================

 generer_html(foret, noms, prediction=...) ecrit un fichier .html qui contient :
   - la donnee predite et le vote des arbres (si une prediction est fournie) ;
   - le dessin de CHAQUE arbre, en petits noeuds relies par des traits :
        * noeud gris   = test "variable <= seuil ?"  (gauche = oui, droite = non)
        * noeud colore = feuille (couleur = classe predite)
        * bouton (+) / (-) sur chaque noeud qui a des enfants :
              (+) affiche les enfants, (-) les cache (le noeud reste visible)
        * trait epais noir = chemin suivi par la donnee predite
   - au depart, seule la RACINE de chaque arbre est visible ;
   - boutons "Tout developper" / "Tout reduire" (pour tous les arbres ou pour
     un seul arbre) et "Chemin predit" (developpe seulement le chemin suivi).

 A chaque clic, la disposition est recalculee : les noeuds visibles ne se
 chevauchent jamais, et l'etat des autres branches est conserve.
 Le fichier s'ouvre dans le navigateur (webbrowser.open).
===============================================================================
"""

import html
import json
import webbrowser
from collections import Counter
from pathlib import Path

PALETTE = ["#2a6fbb", "#e07b00", "#2e9d5b", "#8e44ad", "#c0392b", "#7f8c8d"]


# -----------------------------------------------------------------------------
# Conversion de notre arbre en dictionnaire (pour le JavaScript)
# -----------------------------------------------------------------------------

def _enfants(noeud):
    """Retourne les branches nommées et identifiants des enfants d'un Noeud."""
    resultat = []
    for etiquette, enfant in noeud.enfants.items():
        etiquette = str(etiquette)
        if etiquette.startswith(("oui (", "non (")):
            etiquette = etiquette.split(" (")[0]
        resultat.append((etiquette, enfant.identifiant))
    return resultat


def _court(texte, n=30):
    return texte if len(texte) <= n else texte[:n - 1] + "\u2026"


def _nombre(v):
    """Affiche une valeur saisie (nombre ou texte) sans jamais planter."""
    try:
        return f"{float(str(v).replace(',', '.')):.4g}"
    except (TypeError, ValueError):
        return str(v)


def _texte_noeud(d, noms):
    """Retourne (ligne 1, ligne 2) du texte d'un noeud."""
    if d["valeur"] is not None:
        l1 = f"=> {d['valeur']}"
        l2 = "  ".join(f"{c}: {nb}" for c, nb in sorted(d["classes"].items(), key=lambda t: str(t[0])))
        return l1, l2
    var, genre = noms[d["feature"]], d.get("type_split", "numeric")
    if genre == "numeric":
        l1 = f"{var} <= {d['seuil']:.4g} ?"
    elif genre == "categorical_binary":
        groupe = (d.get("condition") or {}).get("groupes", [[]])[0]
        l1 = _court(f"{var} (Binary Split) dans {{{', '.join(map(str, groupe))}}} ?")
    else:
        l1 = f"{var} (Multiway Split) ?"
    return l1, f"n={d['n']}  Gini={d['gini']:.2f}"


def _choisir_enfant(noeud, valeur):
    """Id de l'enfant que suit `valeur` a ce noeud (la saisie peut etre du texte)."""
    d = noeud.data
    enfants = list(noeud.enfants.values())
    genre = d.get("type_split", "numeric")
    if genre == "numeric":
        oui = float(str(valeur).replace(",", ".")) <= d["seuil"]
        return enfants[0] if oui else enfants[1]
    texte = str(valeur).strip()
    if genre == "categorical_binary":
        for i, groupe in enumerate((d.get("condition") or {}).get("groupes", [])):
            if texte in [str(c) for c in groupe]:
                return enfants[i]
        return None
    for etiquette, enfant in noeud.enfants.items():       # multiway : une branche par modalite
        if texte.lower() == str(etiquette).lower() or texte.lower() in str(etiquette).lower():
            return enfant
    return None


def _ids_chemin(arbre, x):
    """Identifiants des noeuds traverses par la donnee x ; s'arrete sans erreur si une valeur est inexploitable."""
    if arbre.racine is None:
        return []
    ids = [arbre.racine.identifiant]
    noeud = arbre.racine
    while noeud.data["valeur"] is None:
        d = noeud.data
        try:
            suivant = _choisir_enfant(noeud, x[d["feature"]])
        except (ValueError, TypeError, KeyError, IndexError):
            suivant = None
        if suivant is None:
            break
        ids.append(suivant.identifiant)
        noeud = suivant
    return ids


def _serialiser(arbre, nid, noms, chemin):
    """Noeud -> dict {id, a, b, leaf, cls, tip, w, path, k:[[etiquette, enfant], ...]}."""
    noeud_source = arbre.rechercher(nid)
    d = noeud_source.data
    l1, l2 = _texte_noeud(d, noms)
    feuille = d["valeur"] is not None
    repartition = ", ".join(f"{c}: {nb}" for c, nb in sorted(d["classes"].items(), key=lambda t: str(t[0])))
    if feuille:
        tip = f"Feuille : classe {d['valeur']}\nn = {d['n']}\nrepartition : {repartition}"
    else:
        tip = (f"{l1}\nn = {d['n']}\n"
               f"Gini = {d['gini']:.4f}\nrepartition : {repartition}")
    noeud = {"id": str(nid), "a": l1, "b": l2, "leaf": feuille,
             "cls": str(d["valeur"]) if feuille else "", "tip": tip,
             "w": max(64, int(max(len(l1) * 6.6, len(l2) * 5.9)) + 16),   # largeur adaptee au texte
             "path": nid in chemin, "k": []}
    if not feuille:
        noeud["k"] = [[lab, _serialiser(arbre, cid, noms, chemin)] for lab, cid in _enfants(noeud_source)]
    return noeud


# -----------------------------------------------------------------------------
# Page web : le dessin est fait en JavaScript (recalcule a chaque clic)
# -----------------------------------------------------------------------------

JS = r"""
const FOREST = __DATA__;
const COUL = __COULEURS__;
const H = 46, ESPACE_Y = 82, MARGE = 26, ECART = 14, R = 9;

const esc = s => String(s).replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// ---- preparation : chaque noeud sait s'il est ouvert, et connait son parent ----
function prepare(n, parent) {
  n.open = false; n.parent = parent;
  n.k.forEach(([lab, e]) => prepare(e, n));
}
function compte(n) { return n.k.reduce((s, [l, e]) => s + 1 + compte(e), 0); }   // descendants
function tous(n, f) { f(n); n.k.forEach(([l, e]) => tous(e, f)); }

// ---- disposition : seuls les noeuds VISIBLES comptent ----
function disposer(racine) {
  let maxW = 0, compteur = 0, maxProf = 0;
  const noeuds = [];
  (function mesure(n) { maxW = Math.max(maxW, n.w); if (n.open) n.k.forEach(([l, e]) => mesure(e)); })(racine);
  const pas = maxW + ECART;
  (function rec(n, prof) {
    noeuds.push(n); n.prof = prof; maxProf = Math.max(maxProf, prof);
    if (n.open && n.k.length) {
      n.k.forEach(([l, e]) => rec(e, prof + 1));
      n.x = (n.k[0][1].x + n.k[n.k.length - 1][1].x) / 2;      // centre au-dessus des enfants
    } else {
      n.x = MARGE + pas / 2 + compteur++ * pas;                  // prochaine case libre
    }
    n.y = MARGE + prof * ESPACE_Y + H / 2;
  })(racine, 0);
  return {noeuds, largeur: MARGE * 2 + Math.max(1, compteur) * pas, hauteur: MARGE * 2 + maxProf * ESPACE_Y + H + R};
}

// ---- dessin SVG ----
function dessiner(arbre) {
  const {noeuds, largeur, hauteur} = disposer(arbre.racine);
  const liens = [], boites = [], etiquettes = [];
  noeuds.forEach(n => {
    if (n.open) n.k.forEach(([lab, e], i) => {
      const actif = n.path && e.path;
      const x0 = n.x, y0 = n.y + H / 2, x1 = e.x, y1 = e.y - H / 2, ym = (y0 + y1) / 2;
      liens.push(`<path d="M${x0} ${y0} C${x0} ${ym} ${x1} ${ym} ${x1} ${y1}" fill="none" ` +
                 `stroke="${actif ? '#111' : '#9a9a9a'}" stroke-width="${actif ? 3.2 : 1.6}"/>`);
      etiquettes.push(`<text x="${(x0 + x1) / 2 + (i === 0 ? -12 : i === n.k.length - 1 ? 12 : 0)}" y="${ym + 4}" font-size="11" ` +
                      `text-anchor="middle" fill="${actif ? '#111' : '#555'}" stroke="#fff" stroke-width="3" ` +
                      `paint-order="stroke" font-weight="${actif ? 700 : 400}">${lab}</text>`);
    });
  });
  noeuds.forEach(n => {
    const couleur = n.leaf ? COUL[n.cls] : '#8a8a85';
    const fond = n.leaf ? couleur : '#eeeeea';
    const lx = n.x - n.w / 2, ly = n.y - H / 2;
    let s = `<g class="noeud${n.k.length ? ' ouvrable' : ''}" data-id="${n.id}">` +
            `<title>${esc(n.tip)}</title>` +
            `<rect x="${lx}" y="${ly}" width="${n.w}" height="${H}" rx="7" fill="${fond}" ` +
            `fill-opacity="${n.leaf ? 0.22 : 1}" stroke="${n.path ? '#111' : couleur}" stroke-width="${n.path ? 3.2 : 1.4}"/>` +
            `<text x="${n.x}" y="${n.y - 6}" font-size="11.5" font-weight="600" text-anchor="middle" fill="#1c1c1c">${esc(n.a)}</text>` +
            `<text x="${n.x}" y="${n.y + 8}" font-size="10" text-anchor="middle" fill="#444">${esc(n.b)}</text>`;
    if (n.k.length) {                                   // bouton (+)/(-) : seulement si le noeud a des enfants
      const bx = n.x, by = n.y + H / 2;
      s += `<g class="bouton"><circle cx="${bx}" cy="${by}" r="${R}" fill="#fff" stroke="#2a6fbb" stroke-width="1.6"/>` +
           `<text x="${bx}" y="${by + 4.5}" font-size="15" font-weight="700" text-anchor="middle" fill="#2a6fbb">${n.open ? '−' : '+'}</text></g>`;
      if (!n.open)
        s += `<text x="${bx + R + 5}" y="${by + 4}" font-size="10.5" fill="#777" stroke="#fff" stroke-width="3" paint-order="stroke">${compte(n)} noeuds</text>`;
    }
    boites.push(s + '</g>');
  });
  arbre.svg.innerHTML =
    `<svg xmlns="http://www.w3.org/2000/svg" width="${largeur}" height="${hauteur}" ` +
    `font-family="Segoe UI, Arial, sans-serif">${liens.join('')}${etiquettes.join('')}${boites.join('')}</svg>`;
  arbre.index = {}; noeuds.forEach(n => arbre.index[n.id] = n);
}

// ---- interactions ----
function basculer(arbre, n, ouvert) {
  const avant = n.x;                                    // position a l'ecran avant le changement
  n.open = ouvert === undefined ? !n.open : ouvert;
  dessiner(arbre);
  arbre.zone.scrollLeft += n.x - avant;                 // le noeud clique ne "saute" pas
}
function toutDevelopper(arbre) { tous(arbre.racine, n => n.open = n.k.length > 0); dessiner(arbre); centrer(arbre); }
function toutReduire(arbre)    { tous(arbre.racine, n => n.open = false);          dessiner(arbre); centrer(arbre); }
function cheminPredit(arbre) {
  tous(arbre.racine, n => n.open = n.path && n.k.length > 0);
  dessiner(arbre); centrer(arbre);
}
function centrer(arbre) { arbre.zone.scrollLeft = arbre.racine.x - arbre.zone.clientWidth / 2; }

const arbres = FOREST.map((racine, i) => {
  prepare(racine, null);
  const zone = document.getElementById('zone' + i), svg = zone.querySelector('.svg');
  const a = {racine, zone, svg, index: {}};
  zone.addEventListener('click', e => {
    const g = e.target.closest('.ouvrable');
    if (g) basculer(a, a.index[g.dataset.id]);
  });
  dessiner(a); centrer(a);
  document.getElementById('dev' + i).onclick = () => toutDevelopper(a);
  document.getElementById('red' + i).onclick = () => toutReduire(a);
  const bp = document.getElementById('chem' + i); if (bp) bp.onclick = () => cheminPredit(a);
  return a;
});
document.getElementById('devTous').onclick = () => arbres.forEach(toutDevelopper);
document.getElementById('redTous').onclick = () => arbres.forEach(toutReduire);
const bpt = document.getElementById('chemTous'); if (bpt) bpt.onclick = () => arbres.forEach(cheminPredit);
"""

CSS = """
  :root { color-scheme: light; }
  body { margin:0; padding:24px 16px 60px; background:#f6f5f1; color:#1c1c1c;
         font-family:"Segoe UI",Arial,sans-serif; }
  main { max-width:1200px; margin:0 auto; }
  h1 { font-size:26px; margin:0 0 6px; }
  h2 { font-size:18px; margin:0; }
  .sous { color:#555; margin:0 0 14px; }
  .legende { display:flex; flex-wrap:wrap; gap:16px; align-items:center; margin:0 0 14px; font-size:14px; }
  .puce i { display:inline-block; width:14px; height:14px; border-radius:4px; margin-right:6px; vertical-align:-2px; }
  .outils { position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:8px; align-items:center;
            background:#f6f5f1; padding:8px 0 12px; margin:0 0 6px; }
  button { font:inherit; font-size:14px; border:1px solid #c9c7be; border-radius:8px; padding:6px 12px;
           background:#fff; color:#1c1c1c; cursor:pointer; }
  button:hover { border-color:#2a6fbb; color:#2a6fbb; }
  .petit-bouton { font-size:13px; padding:4px 10px; }
  .carte { background:#fff; border:1px solid #dcdad2; border-radius:12px; padding:16px 20px; margin:0 0 18px; }
  .entete { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin:0 0 10px; }
  .actions { display:flex; gap:6px; }
  .defile { overflow-x:auto; }
  .noeud rect { transition:fill-opacity .1s; }
  .ouvrable { cursor:pointer; }
  .ouvrable:hover rect { stroke-width:2.4; }
  .deux { display:grid; grid-template-columns:minmax(220px,1fr) 2fr; gap:28px; }
  @media (max-width:700px) { .deux { grid-template-columns:1fr; } }
  .petit { color:#555; font-size:13px; margin:0 0 6px; }
  table { border-collapse:collapse; font-size:14px; }
  td { padding:3px 14px 3px 0; border-bottom:1px solid #eee; }
  td:last-child { font-variant-numeric:tabular-nums; font-weight:600; }
  .votes { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
  .vote { border:2px solid; border-radius:8px; padding:3px 10px; font-size:14px; background:#fff; }
  .barre { display:flex; height:30px; border-radius:6px; overflow:hidden; color:#fff; font-size:13px; font-weight:600; }
  .barre div { display:flex; align-items:center; justify-content:center; white-space:nowrap; }
  .final { font-size:20px; font-weight:700; margin:14px 0 4px; }
"""


def generer_html(foret, noms, prediction=None, fichier="foret_resultat.html",
                 titre="Random Forest", noms_classes=None, ouvrir=True):
    """
    foret      : RandomForest entrainee
    noms       : noms des variables
    prediction : None ou dict {"x": donnee, "votes": [classe de chaque arbre],
                 "final": classe gagnante, "vraie_classe": (facultatif)}
    noms_classes : dict facultatif {classe: "texte de la legende"}
    Retourne le chemin du fichier ecrit.
    """
    noms_classes = noms_classes or {}
    classes = sorted({n.data["valeur"] for a in foret.arbres for n in a.arbre.parcours_largeur()
                      if n.data["valeur"] is not None}, key=str)
    couleurs = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(classes)}
    e = html.escape

    legende = "".join(
        f'<span class="puce"><i style="background:{couleurs[c]}"></i>{e(str(noms_classes.get(c, c)))}</span>'
        for c in classes)

    bloc_prediction = ""
    chemins = [()] * len(foret.arbres)
    if prediction is not None:
        x, votes, final = prediction["x"], prediction["votes"], prediction["final"]
        chemins = [_ids_chemin(a.arbre, x) for a in foret.arbres]
        utilisees = []                                  # variables testees le long des chemins
        for a, ids in zip(foret.arbres, chemins):
            for nid in ids:
                d = a.arbre.rechercher(nid).data
                if d["valeur"] is None and d["feature"] not in utilisees:
                    utilisees.append(d["feature"])
        valeurs = "".join(f"<tr><td>{e(noms[j])}</td><td>{e(_nombre(x[j]))}</td></tr>" for j in utilisees)
        compte = Counter(votes)
        barre = "".join(
            f'<div style="width:{100 * compte[c] / len(votes):.1f}%;background:{couleurs[c]}">'
            f'{e(str(c))} : {compte[c]}</div>' for c in classes if compte[c])
        puces = "".join(
            f'<span class="vote" style="border-color:{couleurs[v]}">Arbre {i + 1} &rarr; <b>{e(str(v))}</b></span>'
            for i, v in enumerate(votes))
        vraie = ""
        if "vraie_classe" in prediction:
            ok = prediction["vraie_classe"] == final
            vraie = (f'<p>Vraie classe connue : <b>{e(str(prediction["vraie_classe"]))}</b> '
                     f'&mdash; {"prediction correcte" if ok else "prediction fausse"}</p>')
        bloc_prediction = f"""
<section class="carte">
  <h2>Prediction d'une nouvelle donnee</h2>
  <div class="deux" style="margin-top:12px">
    <div><p class="petit">Variables testees dans les arbres :</p>
      <table>{valeurs}</table></div>
    <div><p class="petit">Vote des {len(votes)} arbre(s) :</p>
      <div class="votes">{puces}</div>
      <div class="barre">{barre}</div>
      <p class="final">Prediction finale : <span style="color:{couleurs[final]}">{e(str(final))}</span></p>
      {vraie}</div>
  </div>
</section>"""

    a_prediction = prediction is not None
    donnees = [_serialiser(a.arbre, a.arbre.racine.identifiant, noms, set(ch)) for a, ch in zip(foret.arbres, chemins)]
    cartes = ""
    for i, a in enumerate(foret.arbres):
        sous_titre = ""
        if a_prediction:
            v = prediction["votes"][i]
            sous_titre = f' &mdash; vote : <b style="color:{couleurs[v]}">{e(str(v))}</b>'
        bouton_chemin = (f'<button class="petit-bouton" id="chem{i}">Chemin pr&eacute;dit</button>'
                         if a_prediction else "")
        cartes += (f'<section class="carte"><div class="entete"><h2>Arbre {i + 1}{sous_titre}</h2>'
                   f'<div class="actions"><button class="petit-bouton" id="dev{i}">Tout d&eacute;velopper</button>'
                   f'<button class="petit-bouton" id="red{i}">Tout r&eacute;duire</button>{bouton_chemin}</div></div>'
                   f'<div class="defile" id="zone{i}"><div class="svg"></div></div></section>\n')

    bouton_chemin_tous = '<button id="chemTous">Chemin pr&eacute;dit (tous)</button>' if a_prediction else ""
    code_js = (JS.replace("__DATA__", json.dumps(donnees, ensure_ascii=False).replace("</", "<\\/"))
                 .replace("__COULEURS__", json.dumps({str(c): couleurs[c] for c in classes})))

    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(titre)}</title>
<style>{CSS}</style></head><body><main>
<h1>{e(titre)}</h1>
<p class="sous">{len(foret.arbres)} arbre(s) &middot; chaque noeud gris pose une question (&laquo; oui &raquo; = branche de gauche)
 &middot; chaque noeud color&eacute; est une feuille (classe pr&eacute;dite) &middot; cliquez sur (+) ou (&minus;) pour d&eacute;velopper ou r&eacute;duire une branche.</p>
<div class="legende">{legende}<span>Trait &eacute;pais noir = chemin de la donn&eacute;e pr&eacute;dite</span></div>
{bloc_prediction}
<div class="outils"><button id="devTous">Tout d&eacute;velopper</button><button id="redTous">Tout r&eacute;duire</button>{bouton_chemin_tous}</div>
{cartes}
</main>
<script>{code_js}</script>
</body></html>"""

    chemin_fichier = Path(fichier).resolve()
    chemin_fichier.write_text(page, encoding="utf-8")
    if ouvrir:
        webbrowser.open(chemin_fichier.as_uri())
    return chemin_fichier
