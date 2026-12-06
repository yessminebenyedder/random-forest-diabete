"""Arbre de nœuds reliés, avec parcours DFS et BFS maison."""

from .file import File
from .noeud import Noeud
from .pile import Pile


class ArbreBinaire:
    """Arbre avec liens binaires dédiés et enfants nommés pour le multiway.

    Malgré son nom historique de cours, la classe permet plus de deux enfants
    via `Noeud.enfants`, nécessaire aux splits catégoriels multiway.
    """

    def __init__(self, racine=None):
        self.racine = None
        self._noeuds = {}
        if racine is not None:
            self.definir_racine(racine)

    def definir_racine(self, noeud):
        if not isinstance(noeud, Noeud):
            raise TypeError("La racine doit être un objet Noeud.")
        if self.racine is not None:
            raise ValueError("La racine de l'arbre est déjà définie.")
        if noeud.parent is not None:
            raise ValueError("La racine ne peut pas avoir de parent.")
        if noeud.identifiant in self._noeuds:
            raise ValueError("L'identifiant du nœud existe déjà.")
        self.racine = noeud
        self._noeuds[noeud.identifiant] = noeud
        return noeud

    def ajouter_noeud(self, noeud, parent=None, etiquette=None, cote=None):
        """Ajoute une racine ou relie un enfant nommé (gauche/droite facultatif)."""
        if not isinstance(noeud, Noeud):
            raise TypeError("Le nœud ajouté doit être un objet Noeud.")
        if noeud.identifiant in self._noeuds:
            raise ValueError("L'identifiant du nœud existe déjà.")
        if parent is None:
            return self.definir_racine(noeud)
        if isinstance(parent, (str, int)):
            parent = self.rechercher(parent)
        if parent is None or self._noeuds.get(parent.identifiant) is not parent:
            raise ValueError("Le parent doit appartenir à cet arbre.")
        if etiquette is None:
            raise ValueError("Un enfant doit avoir une étiquette de branche.")
        if etiquette in parent.enfants:
            raise ValueError("Cette étiquette d'enfant existe déjà.")
        if cote not in (None, "gauche", "droite"):
            raise ValueError("Le côté doit être 'gauche', 'droite' ou None.")
        if cote == "gauche" and parent.gauche is not None:
            raise ValueError("L'enfant gauche existe déjà.")
        if cote == "droite" and parent.droite is not None:
            raise ValueError("L'enfant droit existe déjà.")
        noeud.parent = parent
        parent.enfants[etiquette] = noeud
        if cote == "gauche":
            parent.gauche = noeud
        elif cote == "droite":
            parent.droite = noeud
        self._noeuds[noeud.identifiant] = noeud
        return noeud

    def enfant_gauche(self, noeud):
        noeud = self.rechercher(noeud) if not isinstance(noeud, Noeud) else noeud
        return None if noeud is None else noeud.gauche

    def enfant_droit(self, noeud):
        noeud = self.rechercher(noeud) if not isinstance(noeud, Noeud) else noeud
        return None if noeud is None else noeud.droite

    def rechercher(self, identifiant):
        return self._noeuds.get(identifiant)

    def parcours_profondeur(self):
        """DFS préordre (nœud, puis enfants dans l'ordre inverse de pile)."""
        if self.racine is None:
            return []
        pile, resultat = Pile(), []
        pile.empiler(self.racine)
        while not pile.est_vide():
            noeud = pile.depiler()
            resultat.append(noeud)
            for enfant in reversed(list(noeud.enfants.values())):
                pile.empiler(enfant)
        return resultat

    def parcours_largeur(self):
        """BFS par niveaux, utilisant la classe File du package."""
        if self.racine is None:
            return []
        file, resultat = File(), []
        file.enfiler(self.racine)
        while not file.est_vide():
            noeud = file.defiler()
            resultat.append(noeud)
            for enfant in noeud.enfants.values():
                file.enfiler(enfant)
        return resultat

    def hauteur(self):
        """Hauteur en nombre de niveaux : arbre vide 0, racine seule 1."""
        if self.racine is None:
            return 0
        file = File()
        file.enfiler((self.racine, 1))
        hauteur = 0
        while not file.est_vide():
            noeud, niveau = file.defiler()
            hauteur = max(hauteur, niveau)
            for enfant in noeud.enfants.values():
                file.enfiler((enfant, niveau + 1))
        return hauteur

    def compter_noeuds(self):
        return len(self._noeuds)

    def afficher(self):
        """Affiche un dessin ASCII qui supporte aussi les branches multiway."""
        if self.racine is None:
            print("(arbre vide)")
            return
        lignes = [self.racine.tag or str(self.racine.identifiant)]

        def afficher_enfants(noeud, prefixe):
            enfants = list(noeud.enfants.items())
            for index, (etiquette, enfant) in enumerate(enfants):
                dernier = index == len(enfants) - 1
                branche = "+-- " if dernier else "|-- "
                lignes.append(f"{prefixe}{branche}[{etiquette}] {enfant.tag or enfant.identifiant}")
                afficher_enfants(enfant, prefixe + ("    " if dernier else "|   "))

        afficher_enfants(self.racine, "")
        print("\n".join(lignes))
