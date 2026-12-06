"""
===============================================================================
 Evaluation du Random Forest (from scratch) sur la base du diabete
===============================================================================
 Entraine sur data/diabete_train.csv, teste sur data/diabete_test.csv et affiche
 la matrice de confusion et les metriques.

 Execution : python evaluation.py
             python evaluation.py --arbres 50 --seed 1
===============================================================================
"""

import argparse
import time
from collections import Counter

from donnees import (CLASSES_CATEGORIEL, DESCRIPTIONS, FICHIER_CATEGORIEL_TEST,
                     FICHIER_CATEGORIEL_TRAIN, FICHIER_TEST, FICHIER_TRAIN, charger_csv)
from random_forest_treelib import RandomForest


def rapport(y_vrai, y_pred, titre):
    """Matrice de confusion + accuracy, sensibilite, specificite, precision, F1."""
    vp = sum(1 for v, p in zip(y_vrai, y_pred) if v == 1 and p == 1)
    fn = sum(1 for v, p in zip(y_vrai, y_pred) if v == 1 and p == 0)
    fp = sum(1 for v, p in zip(y_vrai, y_pred) if v == 0 and p == 1)
    vn = sum(1 for v, p in zip(y_vrai, y_pred) if v == 0 and p == 0)
    div = lambda a, b: a / b if b else 0.0
    sens, spec = div(vp, vp + fn), div(vn, vn + fp)
    prec = div(vp, vp + fp)
    print(f"\n--- {titre} ({len(y_vrai)} patientes) ---")
    print("                      predit 0   predit 1")
    print(f"  reel 0 (sain)       {vn:8d}   {fp:8d}")
    print(f"  reel 1 (diabete)    {fn:8d}   {vp:8d}")
    print(f"  Accuracy            : {div(vp + vn, len(y_vrai)):.3f}")
    print(f"  Sensibilite         : {sens:.3f}   (diabetiques bien detectees)")
    print(f"  Specificite         : {spec:.3f}   (non diabetiques bien ecartees)")
    print(f"  Precision           : {prec:.3f}")
    print(f"  F1                  : {div(2 * prec * sens, prec + sens):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arbres", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profondeur", type=int, default=None)
    parser.add_argument("--min-split", type=int, default=2)
    parser.add_argument("--min-feuille", type=int, default=1)
    parser.add_argument("--strategie", choices=("binary", "multiway"), default="binary")
    parser.add_argument("--comparer", action="store_true", help="compare Binary et Multiway avec les mêmes données")
    parser.add_argument("--jeu-categoriel", action="store_true", help="utilise les données catégorielles de démonstration")
    args = parser.parse_args()

    fichier_train = FICHIER_CATEGORIEL_TRAIN if args.jeu_categoriel else FICHIER_TRAIN
    fichier_test = FICHIER_CATEGORIEL_TEST if args.jeu_categoriel else FICHIER_TEST
    X, y, _, noms = charger_csv(fichier_train)
    X_t, y_t, _, _ = charger_csv(fichier_test)
    print(f"Entrainement : {len(X)} patientes, classes {dict(Counter(y))}")
    print(f"Test         : {len(X_t)} patientes, classes {dict(Counter(y_t))}")

    strategies = ("binary", "multiway") if args.comparer else (args.strategie,)
    resultats = []
    for strategie in strategies:
        debut = time.time()
        foret = RandomForest(n_arbres=args.arbres, seed=args.seed, strategie=strategie,
                             max_depth=args.profondeur, min_samples_split=args.min_split,
                             min_samples_leaf=args.min_feuille)
        foret.fit(X, y, noms_features=noms)
        print(f"\nForet {strategie} de {args.arbres} arbres entrainee en {time.time() - debut:.1f} s")
        rapport(y, foret.predict(X), f"ENTRAINEMENT ({strategie})")
        pred_test = foret.predict(X_t)
        rapport(y_t, pred_test, f"TEST ({strategie})")
        nodes = [n for a in foret.arbres for n in a.arbre.parcours_largeur()]
        depths = [max(n.data.get("profondeur", 0) for n in a.arbre.parcours_largeur()) for a in foret.arbres]
        resultats.append((strategie, pred_test, len(nodes) / len(foret.arbres), sum(depths) / len(depths)))

    if args.comparer:
        print("\n=== Comparaison sur le même jeu de test ===")
        print("Strategie      Accuracy  Precision  Recall   F1      Noeuds/arbre  Profondeur")
        for strategie, pred, nb_noeuds, profondeur in resultats:
            tp=sum(v==1 and p==1 for v,p in zip(y_t,pred)); fp=sum(v==0 and p==1 for v,p in zip(y_t,pred)); fn=sum(v==1 and p==0 for v,p in zip(y_t,pred))
            acc=sum(v==p for v,p in zip(y_t,pred))/len(y_t); precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0; f1=2*precision*recall/(precision+recall) if precision+recall else 0
            print(f"{strategie:<14} {acc:.3f}     {precision:.3f}      {recall:.3f}   {f1:.3f}   {nb_noeuds:8.1f}     {profondeur:.1f}")

    compteur = Counter()
    for arbre in foret.arbres:
        for noeud in arbre.arbre.parcours_largeur():
            if noeud.data["valeur"] is None:
                compteur[noms[noeud.data["feature"]]] += 1
    print("\n=== Variables les plus utilisees comme coupure ===")
    for nom, nb in compteur.most_common():
        print(f"  {nom:<14} {nb:4d} coupures   {DESCRIPTIONS.get(nom, '')}")

    try:
        if args.jeu_categoriel:
            raise ImportError
        from sklearn.ensemble import RandomForestClassifier
        sk = RandomForestClassifier(n_estimators=args.arbres, random_state=args.seed).fit(X, y)
        rapport(y_t, list(sk.predict(X_t)), "TEST - scikit-learn (reference)")
    except ImportError:
        print("\n(scikit-learn non installe : comparaison ignoree)")


if __name__ == "__main__":
    main()
