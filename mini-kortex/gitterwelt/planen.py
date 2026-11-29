"""Planen durch Probehandeln im Kopf.

Der Agent spielt viele mögliche Handlungsfolgen im Weltmodell durch, alle gleichzeitig auf der GPU,
und bewertet jede:

    Wert = Σ γ^j · erwartete Belohnung im Schritt j   (solange die Episode im Kopf noch läuft)
         + γ^H · Wert-Netz am Ende des Gedankengangs
         + Neugier · Zahl der Felder, die dabei neu in Sicht kämen

Dann führt er den ersten Schritt der besten Folge aus, schaut hin (die Karte wächst) und plant neu.
Den Rest der besten Folge merkt er sich als Startpunkt für den nächsten Plan (wie bei MPC, Model
Predictive Control).

Der Neugier-Bonus ist bewusst einfach: Er zählt unbekannte Felder der Karte, die in Sicht kämen.
Das Weltmodell sagt nicht voraus, was dort liegt. Die echte Neugier aus dem Vorhersagefehler ist
Stufe 3.

Dazu kommen drei Varianten:
- **Metakognition** (einfache Regel): Liegt nichts Kritisches in Sicht (Kiste, Tür, Falle, Ziel,
  Schlüssel), reicht ein kurzer, billiger Plan. Sonst wird tief geplant.
- **Werkzeug auf der Karte**: Ist das Ziel schon gesehen und findet der exakte Planer auf dem
  bekannten Teil der Karte einen sicheren Weg, folgt der Agent ihm.
- **Werkzeug mit voller Sicht**: kennt die ganze Welt. Das ist die Obergrenze, kein fairer Agent.
"""

import time

import numpy as np
import torch

from .welt import (FALLE, FELDER, GROESSE, KISTE, RAUSCHEN, RAUSCHEN_B, SCHLUESSEL, SICHT, TUER, UNBEKANNT, WAND,
                   ZIEL, Welten, plan)
from .wert import GAMMA


def _sichtmaske():
    m = np.zeros((FELDER, FELDER), bool)
    for y in range(GROESSE):
        for x in range(GROESSE):
            for dy in range(-SICHT, SICHT + 1):
                for dx in range(-SICHT, SICHT + 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < GROESSE and 0 <= nx < GROESSE:
                        m[y * GROESSE + x, ny * GROESSE + nx] = True
    return m


SICHTMASKE = _sichtmaske()


def zufallsfolgen(rng, anzahl, tiefe, weiter=0.6):
    """Zufällige Handlungsfolgen mit Gewohnheit: meist in dieselbe Richtung weiter, ab und zu aufheben/benutzen."""
    p = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1])
    a = rng.choice(6, size=(anzahl, tiefe), p=p)
    for j in range(1, tiefe):
        bleiben = (a[:, j - 1] < 4) & (rng.random(anzahl) < weiter)
        a[bleiben, j] = a[bleiben, j - 1]
    return a


class Planer:
    def __init__(self, weltmodell, wert, kandidaten=128, tiefe=12, neugier=0.01, gamma=GAMMA, seed=0, geraet="cpu"):
        self.wm, self.wert = weltmodell.eval(), wert.eval()
        self.kandidaten, self.tiefe, self.neugier, self.gamma = kandidaten, tiefe, neugier, gamma
        self.rng = np.random.default_rng(seed)
        self.geraet = geraet
        self.sicht = torch.as_tensor(SICHTMASKE, device=geraet)
        self.vorrat = None  # Rest der besten Folge je Welt
        self.rechenschritte = 0  # Weltmodell-Schritte mal Kandidaten, als Maß für den Aufwand

    def zuruecksetzen(self, anzahl):
        self.vorrat = np.zeros((anzahl, self.tiefe), np.int64)
        self.laenge = np.zeros(anzahl, np.int64)  # so viele Handlungen im Vorrat sind gültig
        self.rechenschritte = 0

    @torch.no_grad()
    def bewerten(self, karte, pos, schl, folgen):
        """karte (B, 121), pos (B,), schl (B,) als Tensoren, folgen (B, N, H) → Wert (B, N)."""
        # In Portionen, damit viele Welten mal viele Kandidaten in den Grafikspeicher passen
        stueck = max(1, 8192 // folgen.shape[1])
        teile = []
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.geraet == "cuda"):
            for i in range(0, len(folgen), stueck):
                s = slice(i, i + stueck)
                teile.append(self._bewerten(karte[s], pos[s], schl[s], folgen[s]).float())
        return torch.cat(teile)

    def _bewerten(self, karte, pos, schl, folgen):
        B, N, H = folgen.shape
        h = self.wm.kodieren(karte, pos, schl).repeat_interleave(N, 0)
        a = torch.as_tensor(folgen.reshape(B * N, H), device=self.geraet)
        unbekannt = (karte == UNBEKANNT).repeat_interleave(N, 0)
        lebend = torch.ones(B * N, device=self.geraet)
        wert = torch.zeros(B * N, device=self.geraet)
        gesehen = torch.zeros(B * N, FELDER, dtype=torch.bool, device=self.geraet)
        for j in range(H):
            h = self.wm.schritt(h, a[:, j])
            aus = self.wm.lesen(h)
            p = aus["belohnung"].softmax(-1)
            wert = wert + lebend * self.gamma ** j * (p[:, 2] - p[:, 0])
            gesehen |= self.sicht[aus["agent"].argmax(-1)] & (lebend > 0.5).unsqueeze(1)
            lebend = lebend * (1 - aus["ende"].softmax(-1)[:, 1])
        wert = wert + lebend * self.gamma ** H * self.wert(h)
        neu = (gesehen & unbekannt).sum(1).float()
        self.rechenschritte += B * N * H
        return (wert + self.neugier * neu).view(B, N)

    def handeln(self, welten, auswahl=None, tiefe=None, kandidaten=None):
        """Eine Handlung pro Welt (nur für `auswahl`, sonst alle aktiven)."""
        tiefe, kandidaten = tiefe or self.tiefe, kandidaten or self.kandidaten
        idx = np.flatnonzero(~welten.fertig) if auswahl is None else auswahl
        aktion = np.zeros(len(welten), np.int64)
        if len(idx) == 0:
            return aktion
        folgen = zufallsfolgen(self.rng, len(idx) * kandidaten, tiefe).reshape(len(idx), kandidaten, tiefe)
        # Die erste Kandidatin ist der Rest des letzten besten Plans, aufgefüllt mit Zufall.
        gilt = np.arange(tiefe) < self.laenge[idx, None]
        folgen[:, 0] = np.where(gilt, self.vorrat[idx, :tiefe], folgen[:, 0])
        g = self.geraet
        karte = torch.as_tensor(welten.karte[idx].reshape(len(idx), -1), device=g)
        pos = torch.as_tensor(welten.pos[idx, 0] * GROESSE + welten.pos[idx, 1], device=g)
        schl = torch.as_tensor(welten.schluessel[idx], device=g)
        wert = self.bewerten(karte, pos, schl, folgen)
        beste = folgen[np.arange(len(idx)), wert.argmax(1).cpu().numpy()]
        aktion[idx] = beste[:, 0]
        self.vorrat[idx, :tiefe - 1] = beste[:, 1:]
        self.laenge[idx] = tiefe - 1
        return aktion


# ---------------------------------------------------------------------------
# Agenten: bekommen die Welten (sehen davon nur Karte, Position, Schlüssel) und geben Handlungen zurück
# ---------------------------------------------------------------------------

KRITISCH = [KISTE, FALLE, ZIEL, SCHLUESSEL, SCHLUESSEL + 1, SCHLUESSEL + 2, TUER, TUER + 1, TUER + 2]


def kritisch_in_sicht(welten):
    """Liegt in der Nähe des Agenten etwas, bei dem sich Vorausdenken lohnt?"""
    sicht = SICHTMASKE[welten.pos[:, 0] * GROESSE + welten.pos[:, 1]]
    karte = welten.karte.reshape(len(welten), -1)
    return (np.isin(karte, KRITISCH) & sicht).any(1)


def karten_plan(welten, i):
    """Exakter Plan auf dem bekannten Teil der Karte (Unbekanntes gilt als Wand), oder None."""
    k = welten.karte[i].copy()
    if not (k == ZIEL).any():
        return None
    k[k == UNBEKANNT] = WAND
    k[k == RAUSCHEN_B] = RAUSCHEN
    return plan(k, welten.pos[i], welten.schluessel[i])


class Zufall:
    name = "Zufall"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def zuruecksetzen(self, anzahl):
        self.letzte = self.rng.integers(0, 4, anzahl)

    def __call__(self, welten):
        neu = self.rng.integers(0, 6, len(welten))
        weiter = (self.letzte < 4) & (self.rng.random(len(welten)) < 0.7)
        self.letzte = np.where(weiter, self.letzte, neu)
        return self.letzte


class Planend:
    def __init__(self, planer, name, metakognition=False, werkzeug=False, kurz=(2, 16)):
        self.planer, self.name = planer, name
        self.metakognition, self.werkzeug, self.kurz = metakognition, werkzeug, kurz

    def zuruecksetzen(self, anzahl):
        self.planer.zuruecksetzen(anzahl)
        self.werkzeug_schritte = 0

    def __call__(self, welten):
        aktiv = ~welten.fertig
        aktion = np.zeros(len(welten), np.int64)
        offen = aktiv.copy()
        if self.werkzeug:
            for i in np.flatnonzero(aktiv):
                p = karten_plan(welten, i)
                if p:
                    aktion[i] = p[0]
                    offen[i] = False
                    self.werkzeug_schritte += 1
        if self.metakognition:
            tief = offen & kritisch_in_sicht(welten)
            flach = offen & ~tief
            aktion += self.planer.handeln(welten, np.flatnonzero(tief))
            aktion += self.planer.handeln(welten, np.flatnonzero(flach), tiefe=self.kurz[0], kandidaten=self.kurz[1])
        else:
            aktion += self.planer.handeln(welten, np.flatnonzero(offen))
        return aktion


class VolleSicht:
    name = "Werkzeug mit voller Sicht (Obergrenze)"

    def zuruecksetzen(self, anzahl):
        pass

    def __call__(self, welten):
        aktion = np.zeros(len(welten), np.int64)
        for i in np.flatnonzero(~welten.fertig):
            p = plan(welten.gitter[i], welten.pos[i], welten.schluessel[i])
            aktion[i] = p[0] if p else 0
        return aktion


def spielen(agent, anzahl=500, seed=123, portion=100, protokoll=None):
    """`anzahl` neue Welten, je bis 100 Schritte. Gibt Kennzahlen zurück."""
    rng = np.random.default_rng(seed)
    erfolg, falle, schritte, sackgasse = [], [], [], []
    rechnen = 0
    start = time.time()
    for _ in range(0, anzahl, portion):
        w = Welten(portion, rng)
        agent.zuruecksetzen(portion)
        ergebnis = np.zeros(portion, np.int64)
        while not w.fertig.all():
            aktiv = ~w.fertig
            r, e = w.schritt(agent(w))
            ergebnis[aktiv & (r != 0)] = r[aktiv & (r != 0)]
        erfolg.append(ergebnis == 1)
        falle.append(ergebnis == -1)
        schritte.append(w.schritte.copy())
        # Hat sich der Agent selbst den Weg verbaut (etwa eine Kiste in den Durchgang geschoben)?
        sackgasse.append(np.array([ergebnis[i] == 0 and plan(w.gitter[i], w.pos[i], w.schluessel[i]) is None
                                   for i in range(portion)]))
        if hasattr(agent, "planer"):
            rechnen += agent.planer.rechenschritte
    erfolg, falle = np.concatenate(erfolg), np.concatenate(falle)
    schritte, sackgasse = np.concatenate(schritte), np.concatenate(sackgasse)
    gesamt_schritte = schritte.sum()
    z = {"agent": agent.name, "erfolg": float(erfolg.mean()), "falle": float(falle.mean()),
         "sackgasse": float(sackgasse.mean()),
         "schritte_bei_erfolg": float(schritte[erfolg].mean()) if erfolg.any() else float("nan"),
         "rechnen_pro_schritt": float(rechnen / gesamt_schritte), "sekunden": time.time() - start}
    if protokoll:
        protokoll(z)
    return z
