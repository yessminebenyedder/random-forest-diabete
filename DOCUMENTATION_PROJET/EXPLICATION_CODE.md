# Explication du code

## Parcours d'exécution

### Évaluation en ligne de commande

`evaluation.main()` lit les options argparse, charge les CSV via `donnees.charger_csv`, crée une `RandomForest`, l'entraîne, calcule les prédictions train/test puis affiche matrice de confusion, accuracy, sensibilité, spécificité, précision et F1. `--comparer` exécute les deux stratégies sur les mêmes données. scikit-learn est ensuite utilisé comme référence s'il est installé.

### Parcours interactif

`foret_interactive.main()` propose le jeu numérique ou catégoriel, demande le nombre d'arbres et la stratégie, entraîne une forêt avec sorties détaillées, saisit une observation, affiche les chemins et les votes, puis appelle `visualisation.generer_html`. Les prédictions sont calculées par le modèle ; le HTML les illustre.

## Modules et fonctions

### `donnees.py`

- Les constantes `FICHIER_*`, `DOSSIER`, `DESCRIPTIONS`, `CLASSES` et `ZERO_COMME_MANQUANT` centralisent chemins et métadonnées.
- `charger_csv(chemin)` lit l'en-tête, sépare label, identifiant et variables, convertit les nombres, et transforme les chaînes vides/indicateurs manquants en `None`. Pour les colonnes documentées, zéro devient aussi `None`.
- Limite identifiée : les CSV sont supposés avoir les en-têtes `Label` et `Patient` et des lignes bien formées ; les erreurs de format sont propagées au demandeur.

### `random_forest_treelib.py`

- `gini(y)` compte les classes et calcule `1 - somme(p²)`.
- `_manquante(v)` reconnaît `None` et NaN flottant.
- `_type_colonne(X, j)` infère numérique/catégoriel à partir des valeurs présentes.
- `_encoder_manquants(X, feature_types, medians)` impute les valeurs absentes ; les catégories manquantes deviennent `"(manquant)"`.
- `meilleur_split(...)` énumère les coupures candidates, calcule Gini pondéré et garde le score minimal.
- `gini_pondere(...)` calcule le Gini d'une séparation binaire.
- `ArbreDecision.fit()` vérifie les données, prépare les colonnes puis démarre la récursion. `_construire()` crée un nœud pur ou cherche un split puis rappelle la méthode sur chaque groupe. Les liens numériques et catégoriels binaires vont vers `gauche`/`droite` ; les branches multiway sont indexées par leur nom dans `Noeud.enfants`. `_suivant()` choisit l'enfant d'une observation. `predict()` renvoie une liste de classes ; `chemin()` renvoie classe et étapes ; `afficher()` appelle l'afficheur ASCII du package local.
- `RandomForest.fit()` tire un échantillon bootstrap pour chaque arbre et partage un générateur NumPy avec les arbres. `predict()` prédit avec chaque arbre puis agrège les votes par `Counter`.
- `visualiser_foret()` (optionnelle) calcule une grille de votes sur deux variables et enregistre un graphique matplotlib. Elle suppose précisément des données de deux variables numériques compatibles avec son exemple Oui/Non ; ce n'est pas la visualisation générale du jeu diabète.

### `visualisation.py`

- `_enfants()` adapte le format enfants de l'arbre au format affiché.
- `_court()` raccourcit un libellé, `_nombre()` formate une valeur sans faire échouer la page, `_texte_noeud()` prépare le contenu d'une boîte.
- `_choisir_enfant()` et `_ids_chemin()` recherchent le trajet visuel d'une prédiction ; si la catégorie est inconnue, le chemin visuel s'arrête proprement.
- `_serialiser()` transforme récursivement les objets `Noeud` en dictionnaires consommés par JavaScript.
- `generer_html()` assemble CSS, JavaScript, données sérialisées et sections HTML, écrit le fichier UTF-8 et ouvre le navigateur si `ouvrir=True`.

### `foret_interactive.py`

- `demander_entier()` répète jusqu'à une valeur entière minimale valide ; `demander_oui_non()` normalise quelques réponses oui/non.
- `saisir_observation()` montre une plage ou des catégories vues et collecte les valeurs (entrée vide = manquant). Les valeurs numériques sont conservées comme chaînes et converties lors du parcours du modèle.
- `predire_et_expliquer()` collecte les chemins et votes ; `predire_et_visualiser()` prépare le dictionnaire de prédiction et génère la page.
- `main()` orchestre l'application.

### `evaluation.py`

- `rapport()` calcule les quatre cases de la matrice puis les métriques. Une division par zéro donne `0.0`.
- `main()` gère les options, entraînements, comparaisons et comptage des variables utilisées.
- Limite : le rapport utilise `zip` pour les labels/prédictions ; l'appel interne fournit normalement des tailles égales, mais une validation explicite de cette fonction serait utile si elle était appelée directement avec des longueurs différentes.

### Tests, ressources et HTML

- `structures_avancees/noeud.py` définit les identifiants, données, parent, références binaires et dictionnaire d'enfants nommés. Les nœuds portent les métadonnées du modèle.
- `structures_avancees/arbre.py` définit `ArbreBinaire`, son index d'identifiants, ses liens et ses méthodes d'insertion, recherche, DFS, BFS, hauteur, comptage et affichage. BFS emploie notre `File`, DFS notre `Pile`.
- `structures_avancees/pile.py` implémente LIFO par liste ; `file.py` implémente FIFO par liste et indice de tête, avec compactage périodique.
- `test_structures_avancees.py` couvre structures, cas vides, parcours, recherche et mesures ; `test_random_forest.py` couvre arbre, forêt, splits, données catégorielles et génération HTML.
- `data/*.csv` sont les données d'entraînement/test.
- `foret_resultat*.html` sont des sorties HTML déjà présentes, pas des modules exécutables.
- `requirements.txt` liste les dépendances principales ; `.gitignore` ignore le cache Python, `.vscode` et le HTML numérique, mais le HTML catégoriel est suivi par Git.
