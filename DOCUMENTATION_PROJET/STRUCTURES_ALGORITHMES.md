# Structures de données et algorithmes

Les complexités ci-dessous décrivent l'implémentation actuelle, en précisant les hypothèses. `n` est le nombre de lignes, `p` le nombre de variables, `B` le nombre d'arbres, `m` le nombre d'observations prédites, `h` la profondeur, `c` le nombre de classes/catégories et `u` le nombre de valeurs numériques distinctes.

## Structures de données

| Structure | Où et pourquoi | Coût d'accès / limite |
|---|---|---|
| Listes de listes | `X`, lignes CSV, observations, votes et groupes d'indices ; simples à parcourir et compatibles avec l'implémentation pédagogique | Indexation O(1), parcours O(n) ; mémoire O(np) pour les données |
| `dict` | Métadonnées des nœuds, conditions de split, compteurs de classe, médians et enfants étiquetés | Accès moyen O(1), espace proportionnel aux champs/entrées |
| `set` | Colonnes autorisées, classes/catégories uniques et appartenance aux groupes | Appartenance moyenne O(1), ordre non garanti |
| `Counter` | Comptage des classes et votes, avec ordre d'apparition en cas d'égalité | Construction O(n), espace O(c) |
| `Noeud` et `ArbreBinaire` (package local) | Stockage des données, parenté, liens binaires gauche/droite et enfants nommés multiway | O(N) mémoire ; index de recherche moyen O(1) ; trajet de prédiction O(h) |
| `Pile` (package local) | Support du DFS préordre itératif | empiler/dépiler/sommet O(1) amorti ; espace O(N) au pire |
| `File` (package local) | Support du BFS et du calcul de hauteur | enfiler/défiler/premier O(1) amorti ; compactage occasionnel O(N) ; espace O(N) |
| `numpy.random.Generator` et tableau d'indices | Tirages bootstrap et sous-ensemble de variables sans remplacement | Générer n indices O(n) et espace O(n) par tirage |
| Générateur d'itérateur `combinations` | Énumère les partitions binaires de modalités lorsque leur nombre est ≤12 | Évite de stocker toutes les partitions à la fois, mais le temps total demeure exponentiel |

Les parcours DFS et BFS utilisent réellement nos classes `Pile` et `File`. Aucun heap ou graphe général n'est implémenté. La construction récursive utilise aussi la pile d'appels Python.

## Bibliothèque personnelle `structures_avancees`

Elle remplace la dépendance à une bibliothèque externe d'arbres par des classes lisibles et testables dans le projet.

- **`Noeud`** : identifiant, valeur de feuille, condition, dictionnaire de données du modèle, libellé d'affichage, parent, liens `gauche`/`droite` et dictionnaire ordonné `enfants`. `est_feuille` et `est_decision` différencient les états une fois l'arbre construit.
- **`ArbreBinaire`** : racine et dictionnaire interne identifiant → nœud. Il relie les parents aux enfants nommés ; une insertion binaire renseigne aussi le lien gauche ou droit. Le dictionnaire d'enfants sert aux catégories multiway : malgré le nom du cours, il peut donc contenir plus de deux enfants quand l'algorithme l'exige.
- **DFS** : `parcours_profondeur()` empile la racine puis dépile un nœud et empile ses enfants en ordre inverse. L'ordre observé est préordre, de gauche à droite (ou dans l'ordre d'insertion des branches). Temps O(N), espace O(N) au pire.
- **BFS** : `parcours_largeur()` enfile la racine, défîle un nœud et enfile ses enfants ; il visite les niveaux successifs. Temps O(N), espace O(W), où W est la largeur maximale (O(N) au pire). Il utilise la classe `File`.
- **Recherche** : `rechercher(id)` interroge directement le dictionnaire indexé, O(1) moyen et O(N) pire théorique en cas de collisions.
- **Hauteur** : BFS propage le niveau avec chaque nœud ; retourne 0 pour un arbre vide et 1 pour une racine seule. Temps O(N), espace O(W).
- **Comptage** : `compter_noeuds()` retourne la taille de l'index, O(1) ; l'index coûte O(N) en espace et est maintenu lors des insertions.
- **Affichage** : `afficher()` parcourt les enfants et écrit une représentation ASCII ; temps O(N), espace O(h) de récursion en plus des lignes d'affichage.
- **Pile** : liste Python ; empiler et dépiler en bout de liste sont O(1) amorti, sommet O(1), taille O(1), espace O(N).
- **File** : liste plus indice de tête ; les défilements ne déplacent pas tous les éléments. Les opérations usuelles sont O(1) amorti ; un compactage ponctuel coûte O(N). L'espace est O(N), et une file vidée libère ses références.

Par rapport à une bibliothèque d'arbres préconstruite, ces classes ne proposent que les fonctions nécessaires au projet. Le code garde la responsabilité du modèle, des liens, de la recherche, des parcours et de l'affichage ; cela facilite l'explication pédagogique, mais implique que les invariants et tests de ces opérations sont à la charge du projet.

## Algorithmes

### Gini — `gini`

Compte les classes avec `Counter`, puis calcule `1 - Σ pᵢ²`. Exemple : `[0,0,1,1]` donne `0,5`, une impureté maximale dans ce cas binaire ; `[1,1,1]` donne `0`.

- Temps O(n), espace O(c).
- Avantage : mesure simple de l'hétérogénéité ; limite : ne représente pas directement le coût métier des faux positifs/faux négatifs.

### Recherche de coupure — `meilleur_split`

Pour une variable numérique, trie les valeurs distinctes et teste chaque seuil distinct sauf le maximum. Pour les catégories, `multiway` crée une branche par modalité ; `binary` teste les partitions non redondantes, incluant la première catégorie dans le côté gauche. Au-delà de 12 modalités, le code passe à des coupures un-contre-toutes pour limiter l'explosion. Chaque candidat est noté par la moyenne des Gini enfants pondérée par leur taille ; le score minimal est retenu.

- Numérique : tri O(n log n), puis construction/score de jusqu'à `u-1` coupures par rescans de O(n), soit O(n log n + u n), au plus O(n²) pour `u≤n`. Espace temporaire O(u n) dans les listes de groupes actuellement matérialisées.
- Catégoriel multiway : création des groupes par scans O(c n), puis score linéaire total O(n) ; espace O(n+c).
- Catégoriel binaire avec c≤12 : jusqu'à `2^(c-1)-1` partitions ; temps O(2^c n), espace de travail dominé par les groupes candidats conservés, jusqu'à O(2^c n). Pour c>12, le repli un-contre-toutes coûte O(c n) temps et O(c n) espace actuel.
- Limites : l'énumération exhaustive est pédagogique mais coûteuse ; le seuil de 12 est arbitraire et la recherche numérique recalcule les groupes pour chaque seuil.

### Construction récursive CART — `ArbreDecision._construire`

Chaque nœud tire au hasard k variables, s'arrête si classe pure, gain nul, taille insuffisante ou profondeur limite atteinte, sinon crée les enfants du meilleur split. Exemple : `age ≤ seuil` envoie à gauche, le reste à droite.

Si les coûts locaux sont dominés par les splits numériques, arbre équilibré : somme des tailles au carré par niveau donne O(k n²) par arbre. Dans le pire cas très déséquilibré, les mêmes rescans à tailles n, n-1, … donnent O(k n³). Des catégories à forte cardinalité ajoutent le facteur exponentiel décrit ci-dessus. La mémoire du résultat est O(N) nœuds ; la profondeur récursive est O(h). Les listes temporaires de candidats peuvent dépasser la mémoire du seul arbre, jusqu'à O(n²) par split numérique.

### Forêt aléatoire — `RandomForest.fit`

Pour chaque arbre, tire n indices avec remise, copie les exemples tirés, puis construit un arbre qui échantillonne k variables à chaque nœud. Le bootstrap produit en moyenne environ 63,2 % de lignes distinctes (donc 36,8 % absentes) lorsque n est grand.

- Temps dominé par B fois le coût de construction d'arbre : environ O(B k n²) dans le cas numérique équilibré ; jusqu'à O(B k n³) en forme dégénérée, avec coût catégoriel supplémentaire.
- Mémoire persistante O(B N) nœuds, plus les bootstrap/data et structures temporaires. Pour des arbres binaires non élagués, N=O(n) ; arbres multiway ont aussi au plus O(n) feuilles, donc O(n) nœuds.
- Avantage : diversité des arbres réduit souvent la variance ; limite : coût mémoire/entraînement, et aucune garantie d'amélioration sur petit échantillon.

### Vote — `RandomForest.predict`

Chaque arbre suit au plus h liens par observation ; les B classes sont regroupées par `Counter`.

- Temps O(B m h) pour les parcours, plus O(Bm) pour agrégation.
- Espace O(Bm) pour les listes de prédictions conservées, plus O(B) de vote par observation.
- Égalité des votes : `Counter.most_common(1)` tranche selon l'ordre d'apparition des votes ; ce détail peut influencer les égalités.

### Métriques — `evaluation.rapport`

Un passage sur les paires vrai/prédit calcule VP, VN, FP et FN, puis les ratios.

- Temps O(n), espace O(1) hors compteurs scalaires.
- Sensibilité et précision peuvent être très différentes de l'accuracy ; toutes sont présentées, mais le seuil de décision est un vote majoritaire fixe.

### Sérialisation et dessin — `visualisation.py`

La conversion d'un arbre visite chaque nœud une fois : O(N) temps et O(N) espace sérialisé. Le JavaScript recalcule les positions des nœuds visibles lors d'une interaction : O(V) par redessin pour V nœuds visibles, avec SVG proportionnel à V. Cela reste léger pour ces données, mais « tout développer » sur un grand arbre peut produire une page large et un redessin coûteux.

## Complexité théorique et mesures observées

Mesure observée avec Python 3.14, 5 arbres, seed 42 sur le jeu médical : apprentissage affiché autour de 0,5 s pour chaque stratégie, 212,6 nœuds/arbre en moyenne et profondeur moyenne maximale 16. Ce temps dépend de la machine, de Python et de la graine ; il ne prouve pas les bornes théoriques et n'est pas un benchmark contrôlé.
