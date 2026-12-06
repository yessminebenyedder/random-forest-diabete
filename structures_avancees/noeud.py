"""Nœud générique d'arbre, utilisable pour des décisions binaires ou multiway."""


class Noeud:
    """Porte les données d'un nœud et ses liens vers parent et enfants.

    `gauche` et `droite` représentent les branches binaires. `enfants` est un
    dictionnaire ordonné par insertion, indexé par le libellé de branche ; il
    sert aussi aux arbres multiway.
    """

    def __init__(self, identifiant, valeur=None, condition=None, data=None, tag=""):
        self.identifiant = identifiant
        self.valeur = valeur
        self.condition = condition
        self.data = {} if data is None else data
        self.tag = tag
        self.parent = None
        self.gauche = None
        self.droite = None
        self.enfants = {}

    @property
    def est_feuille(self):
        """Vrai si le nœud n'a ni condition de décision ni enfant."""
        return self.condition is None and not self.enfants

    @property
    def est_decision(self):
        """Vrai si le nœud porte une décision plutôt qu'une classe feuille."""
        return self.condition is not None or bool(self.enfants)

    def __repr__(self):
        return f"Noeud({self.identifiant!r}, tag={self.tag!r})"
