"""Essai de la foret sur un petit jeu synthétique de données mixtes."""

from collections import Counter

import numpy as np

from random_forest_treelib import RandomForest


NOMS = ["Age", "Glucose", "CategorieIMC", "AntecedentsFamiliaux",
        "ActivitePhysique", "Hypertension"]
NOMS_CLASSES = {"Oui": "Diabétique", "Non": "Non diabétique"}


def creer_donnees():
    """Construit 40 exemples; la règle est synthétique et non médicale."""
    categories_imc = ["normal", "surpoids", "obesite"]
    X, y = [], []

    for i in range(40):
        age = 20 + (i * 11) % 51
        glucose = 75 + (i * 29) % 110
        categorie_imc = categories_imc[(i * 2 + i // 3) % len(categories_imc)]
        antecedents = "oui" if i % 3 == 0 or i % 7 == 0 else "non"
        activite = 1 if i % 4 in (0, 1) else 0
        hypertension = 1 if age >= 45 and i % 3 != 0 else 0

        # Règle synthétique de démonstration : « Oui » (diabétique) si le
        # glucose est élevé, ou s'il est moyen avec obésité et antécédents,
        # ou si l'âge, l'IMC, les antécédents et l'inactivité se cumulent.
        # Quelques étiquettes sont inversées pour ajouter du bruit. Ces données
        # inventées servent à tester l'algorithme; elles ne sont pas médicales.
        oui = glucose >= 126
        oui = oui or (glucose >= 100 and categorie_imc == "obesite" and antecedents == "oui")
        oui = oui or (age >= 50 and categorie_imc == "surpoids" and antecedents == "oui" and activite == 0)
        if i in (4, 17, 28, 36):
            oui = not oui

        # Valeurs absentes dans une colonne numérique et une catégorielle.
        if i == 5:
            age = None
        if i == 12:
            categorie_imc = None

        X.append([age, glucose, categorie_imc, antecedents, activite, hypertension])
        y.append("Oui" if oui else "Non")
    return X, y


def precision(y_vrai, y_predit):
    return sum(a == b for a, b in zip(y_vrai, y_predit)) / len(y_vrai)


def afficher_predictions(y_vrai, y_predit):
    print("  #  vrai   prédit  résultat")
    for i, (vrai, predit) in enumerate(zip(y_vrai, y_predit), start=1):
        resultat = "OK" if vrai == predit else "ERREUR"
        print(f"  {i:2}  {vrai:<5}  {predit:<6}  {resultat}")


def detail_votes(foret, client):
    votes = []
    for i, arbre in enumerate(foret.arbres, start=1):
        classe, chemin = arbre.chemin(client)
        votes.append(classe)
        texte_chemin = " -> ".join(chemin) if chemin else "aucune séparation (racine feuille)"
        print(f"  Arbre {i:02}: {classe:<3} | {texte_chemin}")
    compte = Counter(votes)
    prediction = compte.most_common(1)[0][0]
    print(f"  Votes : {dict(compte)} ; prédiction finale : {prediction}")
    return prediction


def afficher_arbre_ascii(arbre):
    """Affiche un arbre avec des caractères ASCII compatibles avec Windows."""
    structure = arbre.arbre

    def parcourir(identifiant, prefixe="", dernier=True):
        noeud = structure.get_node(identifiant)
        print(prefixe + ("`-- " if dernier else "|-- ") + str(noeud.tag))
        enfants = structure.children(identifiant)
        nouveau_prefixe = prefixe + ("    " if dernier else "|   ")
        for i, enfant in enumerate(enfants):
            parcourir(enfant.identifier, nouveau_prefixe, i == len(enfants) - 1)

    racine = structure.get_node(structure.root)
    print(racine.tag)
    enfants = structure.children(structure.root)
    for i, enfant in enumerate(enfants):
        parcourir(enfant.identifier, "", i == len(enfants) - 1)


def entrainer(strategie, X_train, y_train):
    modele = RandomForest(n_arbres=25, seed=42, strategie=strategie)
    return modele.fit(X_train, y_train, noms_features=NOMS)


def empreinte_arbres(foret):
    """Résumé stable pour vérifier que les arbres sont identiques."""
    return [
        [(noeud.identifier, noeud.tag) for noeud in arbre.arbre.all_nodes_itr()]
        for arbre in foret.arbres
    ]


def main():
    X, y = creer_donnees()

    # Mélange reproductible, puis 30 exemples pour l'entraînement et 10 pour le test.
    rng = np.random.default_rng(42)
    ordre = rng.permutation(len(X))
    n_train = int(len(X) * 0.75)
    indices_train, indices_test = ordre[:n_train], ordre[n_train:]
    X_train = [X[i] for i in indices_train]
    y_train = [y[i] for i in indices_train]
    X_test = [X[i] for i in indices_test]
    y_test = [y[i] for i in indices_test]

    print(f"Jeu mixte : {len(X)} lignes, {len(X_train)} entraînement, {len(X_test)} test")
    print("Classes :", dict(Counter(y)))
    print("Colonnes : Age/Glucose numériques; IMC/antécédents catégoriels; activité/hypertension binaires.")
    print("Cible : Oui = diabétique, Non = non diabétique (labels synthétiques).")

    for strategie in ("binary", "multiway"):
        print("\n" + "=" * 72)
        print(f"STRATÉGIE : {strategie.upper()}")
        print("=" * 72)
        foret = entrainer(strategie, X_train, y_train)

        print("\nPremier arbre :")
        afficher_arbre_ascii(foret.arbres[0])

        pred_train = foret.predict(X_train)
        pred_test = foret.predict(X_test)
        print(f"\nPrécision entraînement : {precision(y_train, pred_train):.1%}")
        print(f"Précision test          : {precision(y_test, pred_test):.1%}")
        print("Prédictions sur le jeu test :")
        afficher_predictions(y_test, pred_test)

        client = [46, 145, "obesite", "oui", 0, 1]
        print("\nNouveau client :", dict(zip(NOMS, client)))
        detail_votes(foret, client)

        # Test d'une catégorie absente de l'entraînement et de valeurs manquantes.
        inconnu = [35, 130, "obesite-severe", "oui", 0, 1]
        manquant = [None, None, None, "non", 1, 0]
        try:
            print("Catégorie inconnue (CategorieIMC=obesite-severe) :", foret.predict([inconnu])[0])
        except Exception as erreur:
            print("ERREUR avec la catégorie inconnue :", repr(erreur))
        try:
            print("Valeurs manquantes (Age, Glucose et CategorieIMC) :", foret.predict([manquant])[0])
        except Exception as erreur:
            print("ERREUR avec les valeurs manquantes :", repr(erreur))

        # Un second apprentissage avec la même graine doit refaire les mêmes arbres.
        autre = entrainer(strategie, X_train, y_train)
        identiques = (empreinte_arbres(foret) == empreinte_arbres(autre)
                      and foret.predict(X_test) == autre.predict(X_test))
        print("Même graine : résultats identiques =", identiques)


if __name__ == "__main__":
    main()
