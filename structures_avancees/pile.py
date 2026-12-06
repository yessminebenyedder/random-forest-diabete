"""Pile LIFO fondée sur une liste Python."""


class Pile:
    def __init__(self):
        self._elements = []

    def empiler(self, element):
        self._elements.append(element)

    def depiler(self):
        if self.est_vide():
            raise IndexError("Impossible de dépiler une pile vide.")
        return self._elements.pop()

    def sommet(self):
        if self.est_vide():
            raise IndexError("Une pile vide n'a pas de sommet.")
        return self._elements[-1]

    def est_vide(self):
        return not self._elements

    def taille(self):
        return len(self._elements)
