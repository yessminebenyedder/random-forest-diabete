"""
===============================================================================
 Random Forest "from scratch" avec treelib
===============================================================================

 Objectif
 --------
 Implementer l'algorithme Random Forest (Breiman, 2001) sans utiliser
 RandomForestClassifier de scikit-learn. Tout l'apprentissage est ecrit a la
 main ; seule la STRUCTURE d'arbre (noeuds relies entre eux + affichage)
 vient de la bibliotheque treelib.

 Etapes de l'algorithme et fonctions correspondantes
 ---------------------------------------------------
   1. Bootstrap : tirer n lignes AVEC remise pour chaque arbre
        -> RandomForest.fit()
   2. Tirer k variables au hasard a CHAQUE noeud (k = racine de p par defaut)
        -> ArbreDecision._construire()
   3. Chercher la meilleure coupure parmi ces k variables (critere de Gini)
        -> gini(), gini_pondere(), meilleur_split()
   4. Faire pousser l'arbre jusqu'a des feuilles pures (pas d'elagage)
        -> ArbreDecision._construire()  (recursif)
   5. Predire par vote majoritaire des arbres
        -> RandomForest.predict()

 Notations utilisees dans les commentaires de complexite
 -------------------------------------------------------
   n = nombre d'exemples (lignes)      p = nombre de variables (colonnes)
   k = variables tirees par noeud      B = nombre d'arbres (n_arbres)
   h = profondeur d'un arbre           (h ~ log2(n) si l'arbre est equilibre,
                                        h ~ n dans le pire cas)

 Installation : pip install -r requirements.txt   (numpy, treelib)
 Execution    : python random_forest_treelib.py
 Optionnel    : scikit-learn (comparaison) et matplotlib (graphique) ;
                le programme fonctionne sans eux.
===============================================================================
"""

from collections import Counter   # dictionnaire de comptage (bibliotheque standard)
import math
from itertools import combinations

import numpy as np                 # generateur aleatoire (bootstrap, tirage des variables)
from treelib import Tree           # structure d'arbre : noeuds + liens parent/enfants


# =============================================================================
# 1. FONCTIONS DE CALCUL (critere CART)
# =============================================================================

def gini(y):
    """
    Impurete de Gini d'un noeud :  G = 1 - somme_k (p_k)^2
    ou p_k est la proportion de la classe k dans le noeud.

    G = 0   -> noeud pur (une seule classe)
    G = 0.5 -> melange 50/50 de deux classes (impurete maximale a 2 classes)

    Exemple : y = ["Oui", "Oui", "Oui", "Non"]
              G = 1 - (0.75^2 + 0.25^2) = 0.375

    Complexite : temps O(n) (un passage pour compter), espace O(c)
                 avec c = nombre de classes distinctes.
    """
    n = len(y)
    if n == 0:                      # noeud vide : impurete nulle par convention
        return 0.0
    # Counter(y) compte les occurrences : {"Oui": 3, "Non": 1}
    return 1.0 - sum((c / n) ** 2 for c in Counter(y).values())


def _manquante(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def _type_colonne(X, j):
    valeurs = [r[j] for r in X if not _manquante(r[j])]
    return "numeric" if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in valeurs) else "categorical"


def _encoder_manquants(X, feature_types, medians=None):
    """Impute les numériques par médiane et remplace les catégories absentes par un marqueur."""
    X = [list(row) for row in X]
    medians = {} if medians is None else dict(medians)
    for j, kind in enumerate(feature_types):
        if kind == "numeric":
            vals = sorted(float(row[j]) for row in X if not _manquante(row[j]))
            if j not in medians:
                if not vals:
                    raise ValueError(f"La colonne numérique {j} est entièrement manquante.")
                medians[j] = vals[len(vals) // 2]
            for row in X:
                row[j] = medians[j] if _manquante(row[j]) else float(row[j])
        else:
            for row in X:
                if _manquante(row[j]):
                    row[j] = "(manquant)"
                else:
                    row[j] = str(row[j])
    return X, medians


def meilleur_split(X, y, indices_features, feature_types=None, strategie="binary",
                   min_samples_leaf=1):
    """Cherche la coupure d'impureté minimale sur les colonnes choisies.

    Retourne un dictionnaire décrivant la séparation ou None.
    """
    if not X or not y:
        return None
    feature_types = feature_types or [_type_colonne(X, j) for j in range(len(X[0]))]
    n = len(y)
    base = gini(y)
    meilleur = None
    for j in indices_features:
        groupes = []
        kind = feature_types[j]
        if kind == "numeric":
            valeurs = sorted(set(float(row[j]) for row in X))
            candidats = [("numeric", v, [i for i, row in enumerate(X) if float(row[j]) <= v],
                          [i for i, row in enumerate(X) if float(row[j]) > v])
                         for v in valeurs[:-1]]
        else:
            categories = sorted(set(str(row[j]) for row in X))
            candidats = []
            if strategie == "multiway":
                gs = [[i for i, row in enumerate(X) if str(row[j]) == cat] for cat in categories]
                if len(gs) > 1:
                    candidats.append(("categorical_multiway", categories, gs))
            elif len(categories) > 1:
                if len(categories) <= 12:
                    partitions = (tuple(c) for size in range(1, len(categories))
                                  for c in combinations(categories, size)
                                  if categories[0] in c)
                else:
                    partitions = ((cat,) for cat in categories[:-1])
                for gauche in partitions:
                    gset = set(gauche)
                    gi = [i for i, row in enumerate(X) if str(row[j]) in gset]
                    di = [i for i, row in enumerate(X) if str(row[j]) not in gset]
                    candidats.append(("categorical_binary", (sorted(gset), sorted(set(categories)-gset)), gi, di))
        for cand in candidats:
            typ = cand[0]
            if typ == "numeric":
                _, seuil, gi, di = cand
                index_groups, condition = [gi, di], {"seuil": seuil}
            elif typ == "categorical_binary":
                _, groups, gi, di = cand
                index_groups, condition = [gi, di], {"groupes": groups}
            else:
                _, categories, index_groups = cand
                condition = {"categories": categories}
            if any(len(group) < min_samples_leaf for group in index_groups):
                continue
            score = sum(len(group) / n * gini([y[i] for i in group]) for group in index_groups)
            gain = base - score
            if meilleur is None or score < meilleur["score"]:
                meilleur = {"feature": j, "type_split": typ, "score": score, "gain": gain,
                            "condition": condition, "groupes_indices": index_groups}
    return meilleur


def gini_pondere(y_gauche, y_droite):
    """
    Impurete d'une coupure = moyenne des Gini des deux enfants,
    ponderee par leur taille :

        G_split = (n_g / n) * G(gauche) + (n_d / n) * G(droite)

    C'est cette valeur que l'on cherche a MINIMISER.
    Complexite : temps O(n), espace O(c).
    """
    n = len(y_gauche) + len(y_droite)
    return (len(y_gauche) / n) * gini(y_gauche) + (len(y_droite) / n) * gini(y_droite)


# =============================================================================
# 2. ARBRE DE DECISION stocke dans un treelib.Tree
# =============================================================================

class ArbreDecision:
    """
    Arbre de decision CART construit recursivement.

    Il est stocke dans un objet treelib.Tree. Chaque noeud treelib contient :
      - identifier : un entier unique (1, 2, 3, ... dans l'ordre de creation)
      - tag        : le texte affiche, ex. "Age <= 25 ?" ou "=> Oui {'Oui': 3}"
      - data       : un dictionnaire Python
            noeud interne : {"feature": j, "seuil": s, "valeur": None,
                             "gauche": id_enfant_gauche, "droite": id_enfant_droit}
            feuille       : {"valeur": classe_predite}
        La convention est : valeur != None  <=>  le noeud est une feuille.
    """

    def __init__(self, n_features=None, rng=None, noms_features=None, verbose=False,
                 feature_types=None, strategie="binary", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, features=None):
        self.verbose, self.n_features = verbose, n_features
        self.rng = rng if rng is not None else np.random.default_rng()
        self.noms_features = noms_features
        self.feature_types = feature_types
        self.strategie = strategie
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf
        self.features = features
        self.arbre, self._compteur = Tree(), 0

    def fit(self, X, y):
        X, y = [list(row) for row in X], list(y)
        if not X or len(X) != len(y):
            raise ValueError("X et y doivent contenir le même nombre de lignes non nul.")
        self.noms_features = self.noms_features or [f"X{j}" for j in range(len(X[0]))]
        self.feature_types = self.feature_types or [_type_colonne(X, j) for j in range(len(X[0]))]
        if self.features is not None:
            indices = [self.noms_features.index(v) if isinstance(v, str) else int(v) for v in self.features]
            if not indices:
                raise ValueError("Sélectionnez au moins une variable.")
            self.allowed_features = set(indices)
        else:
            self.allowed_features = set(range(len(X[0])))
        X, self.medians = _encoder_manquants(X, self.feature_types)
        self.arbre, self._compteur = Tree(), 0
        self._construire(X, y, 0, None, "", gini(y))
        return self

    def _construire(self, X, y, profondeur, parent, cote, parent_impurity):
        nid = self._compteur = self._compteur + 1
        counts = dict(Counter(y)); majoritaire = Counter(y).most_common(1)[0][0]
        gini_parent = gini(y)
        marge = "  " * profondeur
        if self.verbose:
            print(f"{marge}Noeud #{nid} (profondeur {profondeur}) : {len(y)} exemples, "
                  f"classes {counts}, Gini = {gini_parent:.4f}")
        data = {"valeur": majoritaire if len(counts) == 1 else None, "n": len(y), "classes": counts,
                "gini": gini_parent, "profondeur": profondeur,
                "majoritaire": majoritaire, "gain": 0.0}
        pure = len(counts) == 1
        candidates = sorted(self.allowed_features)
        k = len(candidates) if self.n_features is None else min(self.n_features, len(candidates))
        if k < len(candidates):
            candidates = list(self.rng.choice(candidates, size=k, replace=False))
        split = None
        if not pure and len(y) >= self.min_samples_split and (self.max_depth is None or profondeur < self.max_depth):
            split = meilleur_split(X, y, candidates, self.feature_types, self.strategie,
                                   self.min_samples_leaf)
        if split is None or split["gain"] <= 1e-12:
            if self.verbose:
                raison = "classe pure" if pure else "aucune separation utile trouvee"
                print(f"{marge}  -> Feuille : classe predite = {majoritaire} ({raison})")
            data["valeur"] = majoritaire
            tag = f"{cote}=> {majoritaire} {counts}"
            self.arbre.create_node(tag=tag, identifier=nid, parent=parent, data=data)
            return nid
        data.update({"feature": split["feature"], "type_split": split["type_split"],
                     "condition": split["condition"], "gain": split["gain"], "score": split["score"], "enfants": {}})
        if "seuil" in split["condition"]: data["seuil"] = split["condition"]["seuil"]
        if self.verbose:
            nom = self.noms_features[split["feature"]]
            print(f"{marge}  -> Variable choisie : {nom}")
            if split["type_split"] == "numeric":
                print(f"{marge}     Separation numerique : {nom} <= {split['condition']['seuil']:.4g}")
            elif split["type_split"] == "categorical_binary":
                groupes = split["condition"]["groupes"]
                print(f"{marge}     Binary Split : {{{', '.join(groupes[0])}}} | {{{', '.join(groupes[1])}}}")
            else:
                cats = split["condition"]["categories"]
                print(f"{marge}     Multiway Split : une branche pour chaque categorie ({', '.join(cats)})")
            print(f"{marge}     Gini avant = {gini_parent:.4f} ; Gini apres = {split['score']:.4f} ; "
                  f"gain = {split['gain']:.4f}")
        tag = f"{cote}{self.noms_features[split['feature']]} ({split['type_split']})"
        self.arbre.create_node(tag=tag, identifier=nid, parent=parent, data=data)
        for group_no, idxs in enumerate(split["groupes_indices"]):
            if split["type_split"] == "categorical_multiway":
                label = str(split["condition"]["categories"][group_no])
            elif split["type_split"] == "categorical_binary":
                label = "{ " + ", ".join(split["condition"]["groupes"][group_no]) + " }"
            else:
                label = "oui (<= seuil)" if group_no == 0 else "non (> seuil)"
            if self.verbose:
                print(f"{marge}     Branche {label} : {len(idxs)} exemples")
            child = self._construire([X[i] for i in idxs], [y[i] for i in idxs], profondeur+1, nid, f"[{label}] ", split["score"])
            data["enfants"][label] = child
        if len(data["enfants"]) == 2:
            data["gauche"], data["droite"] = list(data["enfants"].values())
        return nid

    def _suivant(self, d, x):
        j, valeur = d["feature"], x[d["feature"]]
        if _manquante(valeur): valeur = self.medians.get(j, "(manquant)")
        if d["type_split"] == "numeric":
            return d["gauche"] if float(valeur) <= d["seuil"] else d["droite"]
        valeur = str(valeur)
        if d["type_split"] == "categorical_binary":
            return d["gauche"] if valeur in d["condition"]["groupes"][0] else d["droite"]
        if valeur in d["enfants"]:
            return d["enfants"][valeur]
        return next((child for child in d["enfants"].values()
                     if self.arbre.get_node(child).data["majoritaire"] == d["majoritaire"]),
                    next(iter(d["enfants"].values())))

    def predict(self, X):
        return [self._predire_un(x) for x in X]

    def _predire_un(self, x):
        node = self.arbre.get_node(self.arbre.root)
        while node.data["valeur"] is None: node = self.arbre.get_node(self._suivant(node.data, x))
        return node.data["valeur"]

    def chemin(self, x):
        etapes=[]; node=self.arbre.get_node(self.arbre.root)
        while node.data["valeur"] is None:
            d=node.data; nxt=self._suivant(d,x)
            etapes.append(f"{self.noms_features[d['feature']]} ({d['type_split']}) -> {self.arbre.get_node(nxt).tag}")
            node=self.arbre.get_node(nxt)
        return node.data["valeur"], etapes

    def afficher(self):
        self.arbre.show(sorting=False)


# =============================================================================
# 3. RANDOM FOREST
# =============================================================================

class RandomForest:
    """
    Foret de n_arbres arbres de decision.

    Chaque arbre est entraine sur un echantillon bootstrap different et tire
    ses variables au hasard a chaque noeud : les arbres sont donc differents
    et leurs erreurs se compensent lors du vote.
    """

    def __init__(self, n_arbres=10, n_features=None, seed=None, verbose=False, feature_types=None,
                 strategie="binary", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, features=None):
        self.verbose = verbose          # True : affiche la construction de chaque arbre
        self.n_arbres = n_arbres        # B : nombre d'arbres
        self.n_features = n_features    # k (None -> racine de p, calcule dans fit)
        self.seed = seed                # graine : resultats reproductibles
        self.arbres = []                # liste des ArbreDecision entraines
        self.feature_types, self.strategie = feature_types, strategie
        self.max_depth, self.min_samples_split, self.min_samples_leaf = max_depth, min_samples_split, min_samples_leaf
        self.features = features

    def fit(self, X, y, noms_features=None):
        """
        Entraine les B arbres.

        Complexite : temps O(B * k * n^2) (arbres equilibres),
                     espace O(B * n) pour stocker la foret.
        """
        X = [list(x) for x in X]
        y = list(y)
        # UN SEUL generateur pour toute la foret, partage par tous les arbres
        rng = np.random.default_rng(self.seed)
        n, p = len(X), len(X[0])
        if self.feature_types is None:
            self.feature_types = [_type_colonne(X, j) for j in range(p)]
        # Nombre de variables tirees par noeud : racine de p par defaut (classification)
        k = self.n_features or max(1, int(np.sqrt(p)))
        self.arbres = []
        for b in range(self.n_arbres):
            # ETAPE 1 : bootstrap = n indices tires AVEC remise entre 0 et n-1
            # (certaines lignes apparaissent plusieurs fois, ~37 % n'apparaissent pas)
            idx = rng.integers(0, n, n)
            if self.verbose:
                print("\n" + "=" * 78)
                print(f" ARBRE {b + 1} / {self.n_arbres}")
                print("=" * 78)
                distinctes = sorted(set(int(i) for i in idx))
                absentes = [i for i in range(n) if i not in set(distinctes)]
                print(f"ETAPE 1 - Bootstrap : {n} lignes tirees AVEC remise -> "
                      f"{len(distinctes)} lignes distinctes, {len(absentes)} jamais tirees")
                if n <= 60:
                    print(f"  lignes tirees (numero de ligne, 1er = 0) : {[int(i) for i in idx]}")
                    print(f"  lignes jamais tirees                     : {absentes}")
                print()
            arbre = ArbreDecision(k, rng, noms_features, verbose=self.verbose, feature_types=self.feature_types,
                                  strategie=self.strategie, max_depth=self.max_depth,
                                  min_samples_split=self.min_samples_split, min_samples_leaf=self.min_samples_leaf,
                                  features=self.features)
            arbre.fit([X[i] for i in idx], [y[i] for i in idx])
            if self.verbose:
                print(f"\nArbre {b + 1} obtenu :")
                arbre.afficher()
            self.arbres.append(arbre)
        return self

    def predict(self, X):
        """
        ETAPE 5 : vote majoritaire.

        preds est une liste de B listes (une par arbre) ; zip(*preds) la
        "transpose" pour obtenir, pour chaque exemple, les B votes.
        Complexite : temps O(B * m * h) pour m exemples, espace O(B * m).
        """
        preds = [a.predict(X) for a in self.arbres]       # B listes de m predictions
        return [Counter(col).most_common(1)[0][0] for col in zip(*preds)]


# =============================================================================
# 4. VISUALISATION (optionnelle, necessite matplotlib)
# =============================================================================

def visualiser_foret(foret, X, y, noms, fichier="frontiere_foret.png"):
    """
    Dessine, pour 2 variables, la zone ou la foret predit "Oui" ou "Non"
    (couleur = proportion d'arbres qui votent "Oui"), avec les clients
    d'entrainement par-dessus. Enregistre l'image dans `fichier`.
    """
    import matplotlib
    matplotlib.use("Agg")                            # pas de fenetre : ecriture dans un fichier
    import matplotlib.pyplot as plt

    xs = np.linspace(15, 55, 161)                    # grille d'ages
    ys = np.linspace(10, 60, 201)                    # grille de salaires
    grille = [[a, s] for s in ys for a in xs]
    votes = np.array([a.predict(grille) for a in foret.arbres])   # (B, nb points)
    part_oui = (votes == "Oui").mean(axis=0).reshape(len(ys), len(xs))

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.pcolormesh(xs, ys, part_oui, cmap="RdYlGn", vmin=0, vmax=1, shading="auto")
    fig.colorbar(im, ax=ax, label='Part des arbres qui votent "Oui"')
    for classe, marque in (("Oui", "o"), ("Non", "X")):
        pts = [x for x, c in zip(X, y) if c == classe]
        ax.scatter([a for a, _ in pts], [s for _, s in pts], marker=marque, s=90,
                   c="black", label=f"Client {classe}")
    ax.set_xlabel(noms[0])
    ax.set_ylabel(noms[1] + " (k)")
    ax.set_title(f"Random Forest ({len(foret.arbres)} arbres) : decision par vote")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)
    print(f"Graphique enregistre dans {fichier}")


# =============================================================================
# 5. PROGRAMME PRINCIPAL : exemple des clients A a F
# =============================================================================

if __name__ == "__main__":
    noms = ["Age", "Salaire"]
    # 6 clients : [age, salaire en milliers] et la reponse "Oui"/"Non"
    X = [[20, 15], [25, 20], [30, 25], [35, 40], [45, 50], [50, 55]]
    y = ["Non", "Non", "Oui", "Oui", "Oui", "Non"]

    # --- Verification des calculs de Gini (valeurs attendues en commentaire) ---
    print("=== Gini du noeud de depart (3 Oui, 3 Non) ===")
    print(gini(y))                                     # 0.5

    print("\n=== Test du split 'Age <= 25' ===")
    y_g, y_d = ["Non", "Non"], ["Oui", "Oui", "Oui", "Non"]
    print("Gini gauche  :", gini(y_g))                 # 0
    print("Gini droite  :", gini(y_d))                 # 0.375
    print("Gini pondere :", gini_pondere(y_g, y_d))    # 0.25

    # --- Un arbre seul, avec toutes les variables a chaque noeud ---
    # Graine fixee : "Age <= 25" et "Salaire <= 20" ont le meme Gini (0.25) ;
    # la premiere variable testee gagne, et l'ordre des variables est tire au
    # hasard. Sans graine, la racine changerait d'une execution a l'autre.
    print("\n=== Un seul arbre (toutes les features) ===")
    arbre = ArbreDecision(noms_features=noms, rng=np.random.default_rng(0)).fit(X, y)
    arbre.afficher()
    print("Predictions :", arbre.predict(X))

    # --- La foret : 25 arbres, graine fixee pour des resultats reproductibles ---
    print("\n=== Random Forest (25 arbres) ===")
    foret = RandomForest(n_arbres=25, seed=42).fit(X, y, noms_features=noms)
    print("Premier arbre de la foret :")
    foret.arbres[0].afficher()
    print("Predictions :", foret.predict(X))
    nouveau = [[28, 30]]
    votes = Counter(a.predict(nouveau)[0] for a in foret.arbres)
    print("Nouveau client (28 ans, 30k) :", foret.predict(nouveau), "- votes :", dict(votes))

    # --- Comparaison facultative avec l'arbre de scikit-learn ---
    try:
        from sklearn.tree import DecisionTreeClassifier, export_text
        sk = DecisionTreeClassifier(criterion="gini", random_state=0).fit(X, y)
        print("\n=== Meme arbre avec scikit-learn (pour comparer) ===")
        print(export_text(sk, feature_names=noms))
    except ImportError:
        print("\n(scikit-learn non installe : comparaison ignoree)")

    # --- Graphique facultatif ---
    try:
        visualiser_foret(foret, X, y, noms)
    except ImportError:
        print("(matplotlib non installe : graphique ignore)")
