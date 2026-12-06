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
    """Retourne (ligne 1, ligne 2) : seulement l'information necessaire dans le noeud."""
    if d["valeur"] is not None:
        return str(d["valeur"]), f"n={d['n']}"
    var = noms[d["feature"]]
    if d.get("type_split", "numeric") == "numeric":
        return f"{var} <= {d['seuil']:.4g} ?", ""
    return f"{var} ?", ""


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
<<<<<<< Updated upstream
    """Noeud -> dict {id, a, b, leaf, cls, tip, w, path, k:[[etiquette, enfant], ...]}."""
    noeud_source = arbre.rechercher(nid)
    d = noeud_source.data
=======
    """Noeud -> dict {id, a, b, leaf, cls, info, w, path, k:[[etiquette, enfant], ...]}."""
    d = arbre.get_node(nid).data
>>>>>>> Stashed changes
    l1, l2 = _texte_noeud(d, noms)
    feuille = d["valeur"] is not None
    genre = d.get("type_split", "numeric")
    info = {"n": int(d["n"]), "gini": float(d["gini"]),
            "classes": [[str(c), int(nb)] for c, nb in sorted(d["classes"].items(), key=lambda t: str(t[0]))]}
    if not feuille:
        info["variable"] = str(noms[d["feature"]])
        info["type"] = {"numeric": "Separation numerique", "categorical_binary": "Binary Split",
                        "categorical_multiway": "Multiway Split"}.get(genre, genre)
        if d.get("score") is not None:
            info["score"] = float(d["score"])
        if d.get("gain") is not None:
            info["gain"] = float(d["gain"])
    noeud = {"id": str(nid), "a": l1, "b": l2, "leaf": feuille,
             "cls": str(d["valeur"]) if feuille else "", "info": info,
             "w": max(76, int(max(len(l1) * 7, len(l2) * 5.9)) + 24),      # largeur adaptee au texte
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

const court = (t, m) => t.length > m ? t.slice(0, m - 1) + '\u2026' : t;
const esc = s => String(s).replace(/[&<>"']/g,
  c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// ---- preparation : chaque noeud sait s'il est ouvert, et connait son parent ----
function prepare(n, parent) {
  n.open = false; n.parent = parent;
  n.k.forEach(([lab, e]) => prepare(e, n));
}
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
                      `paint-order="stroke" font-weight="${actif ? 700 : 400}"><title>${esc(lab)}</title>${esc(court(lab, 18))}</text>`);
    });
  });
  noeuds.forEach(n => {
    const couleur = n.leaf ? COUL[n.cls] : '#8a8a85';
    const fond = n.leaf ? couleur : '#eeeeea';
    const lx = n.x - n.w / 2, ly = n.y - H / 2;
    const choisi = selection === n;
    let s = `<g class="noeud" data-id="${n.id}" tabindex="0" role="button">` +
            `<rect x="${lx}" y="${ly}" width="${n.w}" height="${H}" rx="7" fill="${fond}" ` +
            `fill-opacity="${n.leaf ? 0.22 : 1}" stroke="${choisi ? '#2a6fbb' : n.path ? '#111' : couleur}" ` +
            `stroke-width="${choisi ? 4 : n.path ? 3.2 : 1.4}"/>` +
            `<text x="${n.x}" y="${n.y + (n.b ? -4 : 4)}" font-size="12.5" font-weight="600" text-anchor="middle" fill="#1c1c1c">${esc(n.a)}</text>` +
            `<text x="${n.x}" y="${n.y + 12}" font-size="10" text-anchor="middle" fill="#555">${esc(n.b)}</text>`;
    if (n.k.length) {                                   // bouton (+)/(-) : seulement si le noeud a des enfants
      const bx = n.x, by = n.y + H / 2;
      s += `<g class="bouton"><circle cx="${bx}" cy="${by}" r="${R}" fill="#fff" stroke="#2a6fbb" stroke-width="1.6"/>` +
           `<text x="${bx}" y="${by + 4.5}" font-size="15" font-weight="700" text-anchor="middle" fill="#2a6fbb">${n.open ? '−' : '+'}</text></g>`;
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

// ---- panneau de details : s'ouvre au clic sur un noeud ----
let selection = null, arbreSelection = null;
const panneau = document.getElementById('panneau');
const contenu = document.getElementById('contenu');
const ligne = (a, b) => `<div class="info"><span>${esc(a)}</span><b>${esc(b)}</b></div>`;

function montrer(arbre, n) {
  const ancien = arbreSelection;
  selection = n; arbreSelection = arbre;
  const d = n.info;
  let s = `<p class="petit">Arbre ${arbre.numero}</p><h2>${esc(n.leaf ? 'Prediction : ' + n.cls : n.a)}</h2>` +
          `<p class="petit">${esc(n.leaf ? 'Feuille' : d.type)}</p>`;
  if (!n.leaf) s += ligne('Variable', d.variable);
  s += ligne('Nombre de lignes', d.n) + ligne('Gini du noeud', d.gini.toFixed(4));
  if (d.score !== undefined) s += ligne('Gini apres separation', d.score.toFixed(4));
  if (d.gain !== undefined) s += ligne('Gain', d.gain.toFixed(4));
  s += '<h3>Classes</h3>';
  d.classes.forEach(([c, nb]) => {
    const part = 100 * nb / d.n;
    s += ligne(c, `${nb} (${part.toFixed(1)} %)`) +
         `<div class="jauge"><i style="width:${part}%;background:${COUL[c] || '#8a8a85'}"></i></div>`;
  });
  if (!n.leaf) {
    s += '<h3>Branches</h3>';
    n.k.forEach(([lab, e]) => s += `<div class="branche"><b>${esc(lab)}</b><br>${e.info.n} ligne(s)</div>`);
  }
  const chemin = [];
  for (let c = n; c.parent; c = c.parent)
    chemin.unshift(`${c.parent.a} &rarr; ${c.parent.k.find(([l, e]) => e === c)[0]}`);
  if (chemin.length)
    s += '<h3>Chemin depuis la racine</h3><ol>' +
         chemin.map(t => `<li>${esc(t.replace(' &rarr; ', ' \u2192 '))}</li>`).join('') + '</ol>';
  contenu.innerHTML = s;
  contenu.classList.remove('anime'); void contenu.offsetWidth; contenu.classList.add('anime');
  panneau.classList.add('ouvert'); panneau.inert = false; panneau.scrollTop = 0;
  document.body.classList.add('avec-panneau');
  if (ancien && ancien !== arbre) dessiner(ancien);
  dessiner(arbre);
  const marge = n.w / 2 + 12, z = arbre.zone;           // garder le noeud choisi visible
  if (n.x - marge < z.scrollLeft) z.scrollLeft = n.x - marge;
  else if (n.x + marge > z.scrollLeft + z.clientWidth) z.scrollLeft = n.x + marge - z.clientWidth;
  if (window.innerWidth <= 800) {                       // petit ecran : panneau en bas, noeud au-dessus
    const r = arbre.svg.querySelector(`[data-id="${n.id}"]`).getBoundingClientRect();
    window.scrollBy(0, r.top - window.innerHeight * 0.2);
  }
}
function fermer() {
  const ancien = arbreSelection;
  selection = arbreSelection = null;
  panneau.classList.remove('ouvert'); panneau.inert = true;
  document.body.classList.remove('avec-panneau');
  if (ancien) dessiner(ancien);
}
document.getElementById('fermer').onclick = fermer;
document.addEventListener('keydown', e => { if (e.key === 'Escape') fermer(); });

const arbres = FOREST.map((racine, i) => {
  prepare(racine, null);
  const zone = document.getElementById('zone' + i), svg = zone.querySelector('.svg');
  const a = {racine, zone, svg, index: {}, numero: i + 1};
  const clic = e => {
    const g = e.target.closest('.noeud');
    if (!g) return;
    const n = a.index[g.dataset.id];
    if (e.target.closest('.bouton')) basculer(a, n);    // (+)/(-) : ouvrir ou fermer
    else montrer(a, n);                                  // reste du noeud : details
  };
  zone.addEventListener('click', clic);
  zone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); clic(e); }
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
  .noeud { cursor:pointer; }
  .noeud:hover rect { stroke-width:2.6; }
  body.avec-panneau { padding-right:356px; }
  #panneau { position:fixed; z-index:10; top:0; right:0; bottom:0; width:340px; box-sizing:border-box; overflow:auto;
             background:#fff; border-left:1px solid #c9c7be; box-shadow:-6px 0 20px #0002; padding:18px;
             transform:translateX(110%); transition:transform .35s ease; overflow-wrap:anywhere; }
  #panneau.ouvert { transform:none; }
  #panneau h3 { font-size:14px; margin:18px 0 6px; }
  #panneau ol { padding-left:20px; font-size:14px; }
  #fermer { float:right; }
  #contenu.anime { animation:arrive .35s ease; }
  @keyframes arrive { from { opacity:0; transform:translateX(20px); } to { opacity:1; transform:none; } }
  .info { display:flex; justify-content:space-between; gap:12px; padding:5px 0; border-bottom:1px solid #eee; font-size:14px; }
  .jauge { height:7px; background:#eee; border-radius:4px; overflow:hidden; margin:4px 0 8px; }
  .jauge i { display:block; height:100%; }
  .branche { border:1px solid #dcdad2; border-radius:8px; padding:7px 10px; margin-bottom:6px; font-size:14px; }
  @media (max-width:800px) {
    body.avec-panneau { padding-right:16px; padding-bottom:55vh; }
    #panneau { top:auto; left:0; width:auto; height:50vh; border-left:0; border-top:1px solid #c9c7be; transform:translateY(110%); }
  }
  @media (prefers-reduced-motion:reduce) { #panneau { transition:none; } #contenu.anime { animation:none; } }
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
 &middot; chaque noeud color&eacute; est une feuille (classe pr&eacute;dite) &middot; cliquez sur un noeud pour voir ses d&eacute;tails, sur (+) ou (&minus;) pour d&eacute;velopper ou r&eacute;duire une branche.</p>
<div class="legende">{legende}<span>Trait &eacute;pais noir = chemin de la donn&eacute;e pr&eacute;dite</span></div>
{bloc_prediction}
<div class="outils"><button id="devTous">Tout d&eacute;velopper</button><button id="redTous">Tout r&eacute;duire</button>{bouton_chemin_tous}</div>
{cartes}
</main>
<aside id="panneau" inert><button id="fermer" aria-label="Fermer">&times;</button><div id="contenu"></div></aside>
<script>{code_js}</script>
</body></html>"""

    chemin_fichier = Path(fichier).resolve()
    chemin_fichier.write_text(page, encoding="utf-8")
    if ouvrir:
        webbrowser.open(chemin_fichier.as_uri())
    return chemin_fichier