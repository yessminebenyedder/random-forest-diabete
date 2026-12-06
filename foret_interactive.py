"""Lance la foret, explique les votes et ouvre sa visualisation interactive."""

from collections import Counter

from donnees import (
    CLASSES,
    CLASSES_CATEGORIEL,
    DESCRIPTIONS,
    DOSSIER,
    FICHIER_CATEGORIEL_TEST,
    FICHIER_CATEGORIEL_TRAIN,
    FICHIER_TEST,
    FICHIER_TRAIN,
    charger_csv,
)
from random_forest_treelib import RandomForest
from test_data_mixte import NOMS as NOMS_MIXTES, NOMS_CLASSES as CLASSES_MIXTES, creer_donnees
from visualisation import generer_html

FICHIER_HTML = DOSSIER.parent / "foret_resultat.html"
FICHIER_HTML_CATEGORIEL = DOSSIER.parent / "foret_resultat_categoriel.html"
FICHIER_HTML_MIXTE = DOSSIER.parent / "foret_resultat_mixte.html"


def demander_entier(question, minimum):
    """Redemande jusqu'a recevoir un entier valide."""
    while True:
        try:
            valeur = int(input(question).strip())
            if valeur >= minimum:
                return valeur
        except ValueError:
            pass
        print(f"Entrez un entier superieur ou egal a {minimum}.")


def demander_oui_non(question):
    while True:
        reponse = input(question + " (o/n) : ").strip().lower()
        if reponse in ("o", "oui", "y", "yes"):
            return True
        if reponse in ("n", "non", "no"):
            return False


def saisir_observation(noms, X):
    """Demande les valeurs d'une observation numerique ou categorielle."""
    print("\nEntrez les valeurs de la nouvelle observation :")
    observation = []
    for j, nom in enumerate(noms):
        presentes = [ligne[j] for ligne in X if ligne[j] is not None]
        if presentes and all(isinstance(v, (int, float)) for v in presentes):
            info = f"valeurs numeriques vues : {min(presentes):g} a {max(presentes):g}"
        else:
            categories = ", ".join(sorted({str(v) for v in presentes})[:12])
            info = f"categories vues : {categories}"
        texte = input(f"  {nom} ({DESCRIPTIONS.get(nom, nom)}) - {info}; Entree = manquant : ").strip()
        observation.append(texte if texte else None)
    return observation


def predire_et_expliquer(foret, observation, noms_classes):
    """Affiche le chemin et le vote de chaque arbre."""
    print("\n" + "=" * 72)
    print("PREDICTION : chemin suivi dans chaque arbre")
    print("=" * 72)
    votes = []
    for i, arbre in enumerate(foret.arbres, start=1):
        classe, etapes = arbre.chemin(observation)
        votes.append(classe)
        print(f"Arbre {i} :")
        for etape in etapes:
            print(f"  {etape}")
        print(f"  Vote : {noms_classes.get(classe, classe)}")

    compte = Counter(votes)
    gagnant = compte.most_common(1)[0][0]
    print("\nVote final :")
    for classe, nombre in compte.most_common():
        print(f"  {noms_classes.get(classe, classe)} : {nombre}/{len(votes)} arbres")
    print(f"Prediction : {noms_classes.get(gagnant, gagnant)}")
    return gagnant, votes


def predire_et_visualiser(foret, noms, observation, noms_classes, fichier_html):
    gagnant, votes = predire_et_expliquer(foret, observation, noms_classes)
    prediction = {"x": observation, "votes": votes, "final": gagnant}
    chemin = generer_html(
        foret,
        noms,
        prediction,
        fichier=fichier_html,
        titre="Foret aleatoire - classification",
        noms_classes=noms_classes,
    )
    print(f"\nVisualisation ouverte dans le navigateur :\n  {chemin}")


def main():
    print("=== Foret aleatoire interactive ===")
    print("Jeu de donnees :")
    print("  1 = diabete (variables numeriques)")
    print("  2 = diabete (variables categorisees)")
    print("  3 = donnees mixtes de demonstration")
    choix_jeu = input("Votre choix [1] : ").strip()

    if choix_jeu == "3":
        X, y = creer_donnees()
        noms = NOMS_MIXTES
        noms_classes = CLASSES_MIXTES
        fichier_html = FICHIER_HTML_MIXTE
        print(f"Donnees mixtes : {len(X)} exemples synthetiques.")
        print("Cible : Oui = diabetique ; Non = non diabetique (exemples synthetiques).")
    elif choix_jeu == "2":
        fichier_train = FICHIER_CATEGORIEL_TRAIN
        fichier_test = FICHIER_CATEGORIEL_TEST
        noms_classes = CLASSES_CATEGORIEL
        fichier_html = FICHIER_HTML_CATEGORIEL
        X, y, _, noms = charger_csv(fichier_train)
        X_test, _, _, _ = charger_csv(fichier_test)
        print(f"Donnees : {len(X)} exemples d'entrainement, {len(X_test)} exemples de test.")
        print("Classe 0 = non diabetique ; classe 1 = diabetique.")
    else:
        fichier_train = FICHIER_TRAIN
        fichier_test = FICHIER_TEST
        noms_classes = CLASSES
        fichier_html = FICHIER_HTML
        X, y, _, noms = charger_csv(fichier_train)
        X_test, _, _, _ = charger_csv(fichier_test)
        print(f"Donnees : {len(X)} exemples d'entrainement, {len(X_test)} exemples de test.")
        print("Classe 0 = non diabetique ; classe 1 = diabetique.")
    print("Variables disponibles : " + ", ".join(noms))

    n_arbres = demander_entier("Nombre d'arbres : ", 1)
    print("Strategie categorique : 1 = Binary Split, 2 = Multiway Split")
    strategie = "multiway" if input("Votre choix [1] : ").strip() == "2" else "binary"
    nombre_features = max(1, int(len(noms) ** 0.5))
    print(f"Construction avec Gini, {nombre_features} variable(s) tiree(s) au hasard par noeud.")
    print("Les arbres grandissent sans limite de profondeur jusqu'a ce qu'aucune separation utile ne reste.")

    foret = RandomForest(n_arbres=n_arbres, verbose=True, strategie=strategie)
    foret.fit(X, y, noms_features=noms)
    print(f"\nForet terminee : {n_arbres} arbre(s).")

    while True:
        observation = saisir_observation(noms, X)
        predire_et_visualiser(foret, noms, observation, noms_classes, fichier_html)
        if not demander_oui_non("Classer une autre observation ?"):
            break

    print("Fin du programme.")


if __name__ == "__main__":
    main()
