"""Neugier: Erkunden ohne Belohnung (Stufe 3).

Mehrere kleine Weltmodelle (ein **Ensemble**) rechnen dieselben Handlungsfolgen im Kopf voraus. Aus
ihren Vorhersagen für die Felder in Sicht entstehen zwei Neugier-Signale:

- **Überraschung** (naiv): Wie unsicher ist ein Modell, was es gleich sehen wird? Gemessen als Entropie
  der Vorhersage, gemittelt über das Ensemble. Beim Rauschfeld bleibt sie für immer hoch, denn sein
  Flackern ist reiner Zufall. Ein Agent, der Überraschung sucht, bleibt davor stehen ("noisy TV").
- **Uneinigkeit**: Wie sehr widersprechen sich die Modelle? Gemessen als Entropie der mittleren
  Vorhersage minus mittlere Entropie (die Information, die man über die Modelle gewinnen würde). Beim
  Rauschfeld sind sich alle einig, dass es 50:50 steht, die Uneinigkeit ist null. Bei etwas, das die
  Modelle noch nicht gelernt haben (eine Tür, die noch nie aufging), widersprechen sie sich. Diese Idee
  stammt aus Plan2Explore und der Ensemble-Neugier (Pathak u. a., Sekar u. a.).

Dazu kommt der **Kartenbonus** aus Stufe 2: unbekannte Felder, die in Sicht kämen.

Der Erkunder ist der Planer aus Stufe 2, nur dass er nach diesen Signalen statt nach Belohnung plant.
"""

import time

import numpy as np
import torch

from .planen import SICHTMASKE, Planer
from .welt import GROESSE, KISTE, RAUSCHEN, SICHT, TUER, UNBEKANNT, ZIEL, Welten


def _entropie(p):
    return -(p * p.clamp(min=1e-8).log()).sum(-1)


class Erkunder(Planer):
    """Plant nach Neugier. Gewichte: `karte` pro neu sichtbarem Feld, `ueberraschung` und `uneinigkeit`
    pro Schritt (Summe über die Felder in Sicht), `belohnung` für die erwartete äußere Belohnung,
    `gefahr` als Strafe für die vorhergesagte Wahrscheinlichkeit, in eine Falle zu treten. Ohne sie läuft
    ein Erkunder ohne Belohnung oft in Fallen: Ein Ende kostet ihn nur die Neugier danach."""

    def __init__(self, modelle, kandidaten=128, tiefe=8, karte=0.01, ueberraschung=0.0, uneinigkeit=0.0,
                 belohnung=0.0, gefahr=1.0, gamma=0.97, seed=0, geraet="cpu", name="Erkunder"):
        self.modelle = [m.eval() for m in modelle]
        self.wm, self.wert = self.modelle[0], None
        self.kandidaten, self.tiefe, self.gamma = kandidaten, tiefe, gamma
        self.gewichte = {"karte": karte, "ueberraschung": ueberraschung, "uneinigkeit": uneinigkeit,
                         "belohnung": belohnung, "gefahr": gefahr}
        self.rng = np.random.default_rng(seed)
        self.geraet = geraet
        self.sicht = torch.as_tensor(SICHTMASKE, device=geraet)
        self.name = name
        self.signale = {"ueberraschung": [], "uneinigkeit": []}

    def _bewerten(self, karte, pos, schl, folgen):
        B, N, H = folgen.shape
        w = self.gewichte
        hs = [m.kodieren(karte, pos, schl).repeat_interleave(N, 0) for m in self.modelle]
        a = torch.as_tensor(folgen.reshape(B * N, H), device=self.geraet)
        bekannt = (karte != UNBEKANNT).repeat_interleave(N, 0)
        lebend = torch.ones(B * N, device=self.geraet)
        wert = torch.zeros(B * N, device=self.geraet)
        gesehen = torch.zeros_like(bekannt)
        for j in range(H):
            typ, agent, ende, bel, falle = [], [], [], [], []
            for k, m in enumerate(self.modelle):
                hs[k] = m.schritt(hs[k], a[:, j])
                aus = m.lesen(hs[k])
                typ.append(aus["typ"].float().softmax(-1))
                agent.append(aus["agent"].float().softmax(-1))
                ende.append(aus["ende"].float().softmax(-1)[:, 1])
                p = aus["belohnung"].float().softmax(-1)
                bel.append(p[:, 2] - p[:, 0])
                falle.append(p[:, 0])
            typ, agent = torch.stack(typ), torch.stack(agent)
            sicht = self.sicht[agent.mean(0).argmax(-1)] & (lebend > 0.5).unsqueeze(1)
            in_sicht = (sicht & bekannt).float()
            h_einzeln = _entropie(typ).mean(0)  # (BN, 121)
            h_mittel = _entropie(typ.mean(0))
            ueberraschung = (h_einzeln * in_sicht).sum(1)
            uneinigkeit = ((h_mittel - h_einzeln).clamp(min=0) * in_sicht).sum(1)
            uneinigkeit = uneinigkeit + (_entropie(agent.mean(0)) - _entropie(agent).mean(0)).clamp(min=0)
            if j == 0:
                self.signale["ueberraschung"].append(ueberraschung.mean().item())
                self.signale["uneinigkeit"].append(uneinigkeit.mean().item())
            schritt = (w["ueberraschung"] * ueberraschung + w["uneinigkeit"] * uneinigkeit
                       + w["belohnung"] * torch.stack(bel).mean(0) - w["gefahr"] * torch.stack(falle).mean(0))
            wert = wert + lebend * self.gamma ** j * schritt
            gesehen |= sicht
            lebend = lebend * (1 - torch.stack(ende).mean(0))
        self.rechenschritte += B * N * H * len(self.modelle)
        return (wert + w["karte"] * (gesehen & ~bekannt).sum(1).float()).view(B, N)


class ErkunderAgent:
    """Hülle wie in planen.py: gibt allen aktiven Welten eine Handlung."""

    def __init__(self, erkunder):
        self.planer = erkunder
        self.name = erkunder.name

    def zuruecksetzen(self, anzahl):
        self.planer.zuruecksetzen(anzahl)

    def __call__(self, welten):
        return self.planer.handeln(welten)


def _rauschen_in_sicht(w):
    b = np.arange(len(w))[:, None, None]
    v = np.arange(-SICHT, SICHT + 1)
    ys = (w.pos[:, 0, None, None] + v[None, :, None]).clip(0, GROESSE - 1)
    xs = (w.pos[:, 1, None, None] + v[None, None, :]).clip(0, GROESSE - 1)
    ys, xs = np.broadcast_arrays(ys, xs)
    return (w.gitter[np.broadcast_to(b, ys.shape), ys, xs] == RAUSCHEN).any((1, 2))


def erkunden(agent, anzahl=300, seed=321, portion=150, sammeln=False):
    """Erkunden ohne Belohnung. Kennzahlen: Was hat der Agent in 100 Schritten aufgedeckt und getan?

    Mit `sammeln` wird außerdem die Erfahrung im Format von weltmodell.erfahrung_sammeln zurückgegeben.
    """
    from .weltmodell import SCHLUESSEL_DATEN
    from .welt import FELDER, MAX_SCHRITTE
    rng = np.random.default_rng(seed)
    portion = min(portion, anzahl)
    z = {k: [] for k in ["aufgedeckt", "ziel_gesehen", "schluessel", "tuer", "kiste", "ziel", "falle", "rauschen"]}
    erfahrung = {k: [] for k in SCHLUESSEL_DATEN}
    start = time.time()
    for _ in range(0, anzahl, portion):
        w = Welten(portion, rng)
        agent.zuruecksetzen(portion)
        T = MAX_SCHRITTE
        aufgehoben = np.zeros(portion, bool)
        geoeffnet = np.zeros(portion, bool)
        geschoben = np.zeros(portion, bool)
        ergebnis = np.zeros(portion, np.int64)
        rauschen_sicht = np.zeros(portion)
        hat_rauschen = (w.gitter == RAUSCHEN).any((1, 2))
        e = {k: [] for k in SCHLUESSEL_DATEN}
        t = 0
        while not w.fertig.all():
            if sammeln:
                e["welt"].append(w.gitter.reshape(portion, -1).astype(np.int8))
                e["karte"].append(w.karte.reshape(portion, -1).astype(np.int8))
                e["pos"].append((w.pos[:, 0] * GROESSE + w.pos[:, 1]).astype(np.int16))
                e["schl"].append(w.schluessel.astype(np.int8))
                e["gueltig"].append(~w.fertig)
            aktiv = ~w.fertig
            rauschen_sicht += aktiv & _rauschen_in_sicht(w)
            vorher_schl, vorher_tueren = w.schluessel.copy(), ((w.gitter >= TUER).sum((1, 2)))
            vorher_kisten = (w.gitter == KISTE).copy()
            a = agent(w)
            r, ende = w.schritt(a)
            aufgehoben |= aktiv & (w.schluessel != vorher_schl) & (w.schluessel > 0)
            geoeffnet |= aktiv & ((w.gitter >= TUER).sum((1, 2)) < vorher_tueren)
            geschoben |= aktiv & ((w.gitter == KISTE) != vorher_kisten).any((1, 2))
            ergebnis[aktiv & (r != 0)] = r[aktiv & (r != 0)]
            if sammeln:
                e["aktion"].append(a.astype(np.int8))
                e["belohnung"].append(r.astype(np.int8))
                e["ende"].append(ende)
            t += 1
        if sammeln:
            for _ in range(t, T):  # auffüllen auf feste Länge
                for k in ["welt", "karte", "pos", "schl"]:
                    e[k].append(e[k][-1])
                e["aktion"].append(np.zeros(portion, np.int8))
                e["belohnung"].append(np.zeros(portion, np.int8))
                e["ende"].append(np.zeros(portion, bool))
                e["gueltig"].append(np.zeros(portion, bool))
            e["welt"].append(w.gitter.reshape(portion, -1).astype(np.int8))
            e["karte"].append(w.karte.reshape(portion, -1).astype(np.int8))
            e["pos"].append((w.pos[:, 0] * GROESSE + w.pos[:, 1]).astype(np.int16))
            e["schl"].append(w.schluessel.astype(np.int8))
            for k in SCHLUESSEL_DATEN:
                erfahrung[k].append(np.stack(e[k], 1))
        z["aufgedeckt"].append((w.karte != UNBEKANNT).reshape(portion, -1).mean(1))
        z["ziel_gesehen"].append((w.karte == ZIEL).reshape(portion, -1).any(1))
        z["schluessel"].append(aufgehoben)
        z["tuer"].append(geoeffnet)
        z["kiste"].append(geschoben)
        z["ziel"].append(ergebnis == 1)
        z["falle"].append(ergebnis == -1)
        z["rauschen"].append(np.where(hat_rauschen, rauschen_sicht / np.maximum(w.schritte, 1), np.nan))
    werte = {k: float(np.nanmean(np.concatenate(v))) for k, v in z.items()}
    werte["agent"] = agent.name
    werte["sekunden"] = time.time() - start
    if sammeln:
        return werte, {k: np.concatenate(v) for k, v in erfahrung.items()}
    return werte


# ---------------------------------------------------------------------------
# Stufe 3c: aus eigener Erfahrung lernen
# ---------------------------------------------------------------------------

def selbst_lernen(runden=4, episoden=2000, start_episoden=2000, laeufe_start=3000, laeufe_runde=1500, mitglieder=5,
                  d=64, laenge=16, neugierig=True, gewichte=None, kandidaten=64, tiefe=8, geraet="cpu", seed=0,
                  protokoll=print):
    """Schleife ohne Werkzeug: erst zufällig umherlaufen, dann abwechselnd Weltmodelle trainieren und mit
    Neugier (oder, zum Vergleich, weiter zufällig) neue Erfahrung sammeln.

    Rückgabe: (Ensemble, gesamte Erfahrung, Protokoll pro Runde).
    """
    from .planen import Zufall
    from .weltmodell import erfahrung_sammeln, ereignisse, trainieren
    gewichte = gewichte or {"karte": 0.01, "uneinigkeit": 1.0}
    daten = erfahrung_sammeln(start_episoden, seed=seed + 50_000, anteil_plan=0.0)
    verlauf = []
    modelle = [None] * mitglieder
    for runde in range(runden + 1):
        ev = ereignisse(daten)
        laeufe = laeufe_start if runde == 0 else laeufe_runde
        for k in range(mitglieder):
            modelle[k] = trainieren(daten, laeufe=laeufe, laenge=laenge, d=d, block="mixer", ziel="karte",
                                    bootstrap=True, seed=seed * 100 + runde * 10 + k, geraet=geraet,
                                    modell=modelle[k], protokoll=lambda *_: None).eval()
        eintrag = {"runde": runde, "episoden": int(len(daten["gueltig"])), **ev}
        if runde < runden:
            if neugierig:
                agent = ErkunderAgent(Erkunder(modelle, kandidaten=kandidaten, tiefe=tiefe, geraet=geraet,
                                               seed=seed + runde, name="neugierig", **gewichte))
            else:
                agent = Zufall(seed=seed + runde)
            kennzahlen, neu = erkunden(agent, anzahl=episoden, seed=seed + 60_000 + runde, portion=200, sammeln=True)
            eintrag.update({f"erkunden_{k}": v for k, v in kennzahlen.items() if isinstance(v, float)})
            daten = {k: np.concatenate([daten[k], neu[k]]) for k in daten}
        verlauf.append(eintrag)
        protokoll(eintrag)
    return modelle, daten, verlauf
