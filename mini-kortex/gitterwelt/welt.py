"""Die Gitterwelt: ein kleines Feld mit Räumen, Türen, Schlüsseln, Kisten, Fallen und einem Ziel.

Jede Welt ist 11×11 Felder groß und wird zufällig erzeugt, so wie beim Sudoku jedes Rätsel. Eine
senkrechte Wand teilt das Feld, oft teilt eine zweite, waagerechte Wand die rechte Hälfte noch
einmal. In jeder Wand gibt es einen Durchgang, meist eine verschlossene Tür. Zu jeder Tür liegt der
Schlüssel gleicher Farbe auf der Seite, von der man kommt. Das Ziel liegt im letzten Raum.

Handlungen: 0 hoch, 1 rechts, 2 runter, 3 links, 4 aufheben, 5 benutzen.

- Laufen geht auf Boden, Schlüssel, Ziel und Fallen. Läuft man gegen eine Kiste, schiebt man sie,
  wenn dahinter Boden ist. Eine Kiste in der Ecke kommt nie wieder heraus: Manche Fehler lassen
  sich nicht rückgängig machen.
- Aufheben nimmt den Schlüssel unter dem Agenten. Hält er schon einen, legt er den alten dort ab.
- Benutzen öffnet eine angrenzende Tür in der Farbe des gehaltenen Schlüssels. Der Schlüssel ist
  danach verbraucht.
- Das Ziel bringt +1, eine Falle −1, beides beendet die Episode. Nach 100 Schritten ist sie auch
  vorbei.
- Ein **Rauschfeld** ist eine Wand, die bei jedem Hinsehen zufällig hell oder dunkel erscheint.
  Man kann es nie vorhersagen. Es ist eine Falle für naive Neugier (Stufe 3).

Der Agent sieht nur einen Ausschnitt von 5×5 Feldern um sich herum. Was er gesehen hat, merkt er
sich in einer **Karte**, die er selbst aufbaut (Feldtyp `UNBEKANNT`, solange er dort nicht war).

Alles ist auf viele Welten zugleich ausgelegt (Batch), wie die Sudoku-Rätsel.
"""

from collections import deque

import numpy as np

GROESSE = 11
FELDER = GROESSE * GROESSE
SICHT = 2  # Radius: 5×5 Felder
MAX_SCHRITTE = 100

# Feldtypen der wahren Welt
BODEN, WAND, ZIEL, FALLE, KISTE, RAUSCHEN = 0, 1, 2, 3, 4, 5
SCHLUESSEL = 6  # 6, 7, 8: rot, grün, blau
TUER = 9  # 9, 10, 11: rot, grün, blau
TYPEN = 12
# Zusätzliche Zeichen auf der Karte: das Rauschfeld in seiner zweiten Erscheinung, und unbekannt
RAUSCHEN_B, UNBEKANNT = 12, 13
ZEICHEN = 14

HANDLUNGEN = ["hoch", "rechts", "runter", "links", "aufheben", "benutzen"]
RICHTUNG = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

SYMBOLE = {BODEN: ".", WAND: "#", ZIEL: "Z", FALLE: "x", KISTE: "K", RAUSCHEN: "~", RAUSCHEN_B: "~",
           SCHLUESSEL: "r", SCHLUESSEL + 1: "g", SCHLUESSEL + 2: "b",
           TUER: "R", TUER + 1: "G", TUER + 2: "B", UNBEKANNT: " "}

_BEGEHBAR = np.zeros(ZEICHEN, bool)
_BEGEHBAR[[BODEN, ZIEL, FALLE, SCHLUESSEL, SCHLUESSEL + 1, SCHLUESSEL + 2]] = True


# ---------------------------------------------------------------------------
# Werkzeug: ein exakter Planer auf einer bekannten Karte
# ---------------------------------------------------------------------------

def plan(gitter, pos, schluessel=0):
    """Kürzester Weg zum Ziel per Breitensuche, oder None.

    `gitter`: (11, 11) Feldtypen, `pos`: (zeile, spalte), `schluessel`: 0 = keiner, 1–3 = Farbe.
    Der Planer kennt alle Regeln für Schlüssel und Türen, auch das Tauschen beim Aufheben. Er ist aber
    vorsichtig: Kisten, Fallen und Rauschfelder gelten als Wand. Findet er einen Weg, ist das Ziel also
    sicher erreichbar. Das ist das symbolische Werkzeug der Gitterwelt, das Gegenstück zum
    Sudoku-Regelprüfer.

    Zustand der Suche: Position, gehaltener Schlüssel, offene Türen und wo jeder Schlüssel liegt
    (Feldnummer, -1 = in der Hand oder verbraucht).
    """
    g = np.asarray(gitter)
    n = g.shape[1]
    orte = [-1, -1, -1]
    for f in np.flatnonzero((g.reshape(-1) >= SCHLUESSEL) & (g.reshape(-1) < SCHLUESSEL + 3)):
        orte[int(g.reshape(-1)[f]) - SCHLUESSEL] = int(f)
    boden = g.copy()
    boden[(g >= SCHLUESSEL) & (g < SCHLUESSEL + 3)] = BODEN  # Schlüssel stehen im Zustand
    start = (int(pos[0]), int(pos[1]), int(schluessel), 0, tuple(orte))
    vorher = {start: None}
    schlange = deque([start])
    while schlange:
        zustand = schlange.popleft()
        y, x, halt, offen, orte = zustand
        if boden[y, x] == ZIEL:
            wege = []
            while vorher[zustand] is not None:
                zustand, aktion = vorher[zustand]
                wege.append(aktion)
            return wege[::-1]
        nachfolger = []
        for a, (dy, dx) in enumerate(RICHTUNG):
            ny, nx = y + dy, x + dx
            t = boden[ny, nx]
            if t in (BODEN, ZIEL) or (TUER <= t < TUER + 3 and offen >> (t - TUER) & 1):
                nachfolger.append((a, (ny, nx, halt, offen, orte)))
        hier = y * n + x
        if hier in orte:  # aufheben, dabei den gehaltenen Schlüssel hier ablegen
            farbe = orte.index(hier)
            neu = list(orte)
            neu[farbe] = -1
            if halt:
                neu[halt - 1] = hier
            nachfolger.append((4, (y, x, farbe + 1, offen, tuple(neu))))
        if halt:
            farbe = halt - 1
            for dy, dx in RICHTUNG:
                if boden[y + dy, x + dx] == TUER + farbe and not offen >> farbe & 1:
                    nachfolger.append((5, (y, x, 0, offen | 1 << farbe, orte)))
                    break
        for a, neu in nachfolger:
            if neu not in vorher:
                vorher[neu] = (zustand, a)
                schlange.append(neu)
    return None


# ---------------------------------------------------------------------------
# Welten erzeugen
# ---------------------------------------------------------------------------

def _region(g, start):
    """Alle Felder, die von `start` aus ohne Türen erreichbar sind (Kisten und Fallen zählen als frei)."""
    gesehen = {start}
    schlange = deque([start])
    while schlange:
        y, x = schlange.popleft()
        for dy, dx in RICHTUNG:
            n = (y + dy, x + dx)
            if n not in gesehen and g[n] in (BODEN, ZIEL, FALLE, KISTE) or (
                    n not in gesehen and SCHLUESSEL <= g[n] < SCHLUESSEL + 3):
                gesehen.add(n)
                schlange.append(n)
    return gesehen


def welt_erzeugen(rng):
    """Eine zufällige, sicher lösbare Welt: (gitter (11, 11), startposition (2,))."""
    n = GROESSE
    while True:
        g = np.zeros((n, n), np.int64)
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WAND
        farben = rng.permutation(3)
        durchgaenge = []
        c = int(rng.integers(3, 8))
        g[1:-1, c] = WAND
        r = int(rng.integers(1, n - 1))
        g[r, c] = TUER + farben[0] if rng.random() < 0.75 else BODEN
        durchgaenge.append((r, c))
        zweite = rng.random() < 0.6
        if zweite:
            r2 = int(rng.integers(3, 8))
            g[r2, c + 1:-1] = WAND
            x2 = int(rng.integers(c + 1, n - 1))
            g[r2, x2] = TUER + farben[1] if rng.random() < 0.75 else BODEN
            durchgaenge.append((r2, x2))

        nah = set()
        for y, x in durchgaenge:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nah.add((y + dy, x + dx))

        # Räume: links, der Raum hinter dem ersten Durchgang, der Raum hinter dem zweiten.
        # Zum Abgrenzen gelten die Durchgänge kurz als Wand.
        zu = g.copy()
        for f in durchgaenge:
            zu[f] = WAND
        links = _region(zu, (1, 1))
        if zu[r, c + 1] == WAND:  # der erste Durchgang endet an der zweiten Wand
            continue
        raum1 = _region(zu, (r, c + 1))
        raeume = [links, raum1]
        if zweite:
            oben, unten = (r2 - 1, x2), (r2 + 1, x2)
            if (oben in raum1) == (unten in raum1):
                continue
            raeume.append(_region(zu, unten if oben in raum1 else oben))
        def frei(raum, auch=()):
            kandidaten = sorted(f for f in raum if g[f] == BODEN and f not in nah and f not in auch)
            return kandidaten

        belegt = set()

        def setze(raum, typ):
            k = frei(raum, belegt)
            if not k:
                return None
            f = k[int(rng.integers(len(k)))]
            g[f] = typ
            belegt.add(f)
            return f

        k_links = frei(links)
        if len(k_links) < 3:
            continue
        start = k_links[int(rng.integers(len(k_links)))]
        belegt.add(start)
        for i, (y, x) in enumerate(durchgaenge):
            if TUER <= g[y, x] < TUER + 3:
                farbe = g[y, x] - TUER
                vorne = set().union(*raeume[:i + 1])
                setze(vorne, SCHLUESSEL + farbe)
        if setze(raeume[-1], ZIEL) is None:
            continue
        alles = set().union(*raeume)
        for _ in range(int(rng.integers(0, 4))):
            setze(alles, FALLE)
        for _ in range(int(rng.integers(0, 3))):
            setze(alles, KISTE)
        if rng.random() < 0.5:
            wand = [(y, c) for y in range(1, n - 1) if g[y, c] == WAND and (y, c) not in nah]
            if wand:
                g[wand[int(rng.integers(len(wand)))]] = RAUSCHEN
        # Eine zufällige Drehung oder Spiegelung, damit der Start nicht immer links liegt
        marke = np.zeros((n, n), bool)
        marke[start] = True
        k = int(rng.integers(4))
        g, marke = np.rot90(g, k), np.rot90(marke, k)
        if rng.random() < 0.5:
            g, marke = g[:, ::-1], marke[:, ::-1]
        g = np.ascontiguousarray(g)
        start = np.argwhere(marke)[0]
        if plan(g, start) is not None:
            return g, start


# ---------------------------------------------------------------------------
# Viele Welten zugleich
# ---------------------------------------------------------------------------

class Welten:
    """`anzahl` Welten, die alle gleichzeitig einen Schritt machen.

    Zustand: gitter (B, 11, 11), pos (B, 2), schluessel (B,), schritte (B,), fertig (B,),
    karte (B, 11, 11): was der Agent bisher gesehen hat.
    """

    def __init__(self, anzahl, rng, max_schritte=MAX_SCHRITTE):
        self.rng = rng
        self.max_schritte = max_schritte
        welten = [welt_erzeugen(rng) for _ in range(anzahl)]
        self.gitter = np.stack([w[0] for w in welten])
        self.pos = np.stack([w[1] for w in welten]).astype(np.int64)
        self.schluessel = np.zeros(anzahl, np.int64)
        self.schritte = np.zeros(anzahl, np.int64)
        self.fertig = np.zeros(anzahl, bool)
        self.karte = np.full((anzahl, GROESSE, GROESSE), UNBEKANNT, np.int64)
        self._hinsehen()

    def __len__(self):
        return len(self.pos)

    def _hinsehen(self):
        """Den 5×5-Ausschnitt um den Agenten in die Karte schreiben (Rauschfelder zufällig hell/dunkel)."""
        b = np.arange(len(self))[:, None, None]
        versatz = np.arange(-SICHT, SICHT + 1)
        ys = (self.pos[:, 0, None, None] + versatz[None, :, None]).clip(0, GROESSE - 1)
        xs = (self.pos[:, 1, None, None] + versatz[None, None, :]).clip(0, GROESSE - 1)
        ys, xs = np.broadcast_arrays(ys, xs)
        sicht = self.gitter[b, ys, xs]
        flackern = self.rng.random(sicht.shape) < 0.5
        sicht = np.where((sicht == RAUSCHEN) & flackern, RAUSCHEN_B, sicht)
        self.karte[np.broadcast_to(b, ys.shape), ys, xs] = sicht

    def schritt(self, aktion):
        """Alle Welten führen ihre Handlung aus. Rückgabe: belohnung (B,), ende (B,).

        Bereits beendete Welten bleiben, wie sie sind (Handlung wird ignoriert, Belohnung 0).
        """
        aktion = np.asarray(aktion)
        B = len(self)
        b = np.arange(B)
        aktiv = ~self.fertig
        belohnung = np.zeros(B, np.int64)
        g = self.gitter

        # Laufen und Schieben
        laufen = aktiv & (aktion < 4)
        d = RICHTUNG[np.minimum(aktion, 3)]
        ziel = (self.pos + d).clip(0, GROESSE - 1)
        t = g[b, ziel[:, 0], ziel[:, 1]]
        hinter = (ziel + d).clip(0, GROESSE - 1)
        th = g[b, hinter[:, 0], hinter[:, 1]]
        schieben = laufen & (t == KISTE) & (th == BODEN)
        geht = laufen & (_BEGEHBAR[t] | schieben)
        sb = np.flatnonzero(schieben)
        g[sb, hinter[sb, 0], hinter[sb, 1]] = KISTE
        g[sb, ziel[sb, 0], ziel[sb, 1]] = BODEN
        self.pos[geht] = ziel[geht]

        # Aufheben (tauscht, wenn schon ein Schlüssel gehalten wird)
        unter = g[b, self.pos[:, 0], self.pos[:, 1]]
        auf = np.flatnonzero(aktiv & (aktion == 4) & (unter >= SCHLUESSEL) & (unter < SCHLUESSEL + 3))
        ablage = np.where(self.schluessel[auf] > 0, self.schluessel[auf] - 1 + SCHLUESSEL, BODEN)
        self.schluessel[auf] = unter[auf] - SCHLUESSEL + 1
        g[auf, self.pos[auf, 0], self.pos[auf, 1]] = ablage

        # Benutzen: angrenzende Tür in der Farbe des Schlüssels öffnen
        benutzen = aktiv & (aktion == 5) & (self.schluessel > 0)
        geoeffnet = np.zeros(B, bool)
        for dy, dx in RICHTUNG:
            ny, nx = self.pos[:, 0] + dy, self.pos[:, 1] + dx
            passt = benutzen & (g[b, ny, nx] == TUER + self.schluessel - 1)
            g[passt, ny[passt], nx[passt]] = BODEN
            geoeffnet |= passt
        self.schluessel[geoeffnet] = 0

        unter = g[b, self.pos[:, 0], self.pos[:, 1]]
        belohnung[aktiv & (unter == ZIEL)] = 1
        belohnung[aktiv & (unter == FALLE)] = -1
        self.schritte[aktiv] += 1
        ende = aktiv & ((unter == ZIEL) | (unter == FALLE) | (self.schritte >= self.max_schritte))
        self.fertig |= ende
        self._hinsehen()
        return belohnung, ende

    def als_text(self, i, karte=False):
        """Welt (oder Karte) `i` als Text, @ = Agent."""
        quelle = self.karte[i] if karte else self.gitter[i]
        zeilen = []
        for y in range(GROESSE):
            zeile = ""
            for x in range(GROESSE):
                zeile += "@" if (y, x) == tuple(self.pos[i]) else SYMBOLE[int(quelle[y, x])]
            zeilen.append(zeile)
        halt = " rgb"[self.schluessel[i]]
        return "\n".join(zeilen) + (f"\nhält Schlüssel {halt}" if self.schluessel[i] else "")
