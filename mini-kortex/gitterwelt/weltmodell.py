"""Das Weltmodell: Was passiert, wenn ich das tue?

Das Modell bekommt die Karte des Agenten (was er bisher gesehen hat), seine Position, den
gehaltenen Schlüssel und eine Handlung. Es sagt voraus, wie die Welt danach aussieht, wo der Agent
steht, was er hält, ob es eine Belohnung gibt und ob die Episode endet.

Gerechnet wird im **latenten Raum** (Idee von JEPA, Dreamer und MuZero): Die Karte wird einmal in
einen Vektor pro Feld übersetzt (kodieren). Danach rechnet nur noch der Übergang Zustand → Zustand,
Schritt für Schritt, ohne zwischendurch wieder ein Bild zu erzeugen. Abgelesen (lesen) wird nur zum
Lernen und Messen. So kann das Modell viele Schritte "im Kopf" vorausdenken.

Der Übergang ist derselbe Baustein wie im Sudoku-Denkkern (Mixer- oder Attention-Block). Trainiert
wird mit Läufen, die mehrere Schritte im latenten Raum vorausrechnen und dabei jeden Schritt mit der
echten Welt vergleichen. Vorhergesagt werden nur Felder, die der Agent schon kennt: Was hinter der
nächsten Ecke liegt, kann niemand wissen.
"""

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_kortex.modell import BLOECKE

from .welt import FELDER, GROESSE, MAX_SCHRITTE, RAUSCHEN, TYPEN, UNBEKANNT, ZEICHEN, Welten, plan


# ---------------------------------------------------------------------------
# Erfahrung sammeln
# ---------------------------------------------------------------------------

def _sammeln_teil(args):
    anzahl, seed, anteil_plan = args
    rng = np.random.default_rng(seed)
    w = Welten(anzahl, rng)
    T = MAX_SCHRITTE
    welt = np.zeros((anzahl, T + 1, FELDER), np.int8)
    karte = np.zeros((anzahl, T + 1, FELDER), np.int8)
    pos = np.zeros((anzahl, T + 1), np.int16)
    schl = np.zeros((anzahl, T + 1), np.int8)
    aktion = np.zeros((anzahl, T), np.int8)
    belohnung = np.zeros((anzahl, T), np.int8)
    ende = np.zeros((anzahl, T), bool)
    gueltig = np.zeros((anzahl, T), bool)
    mit_plan = rng.random(anzahl) < anteil_plan
    vorrat = [[] for _ in range(anzahl)]
    letzte = rng.integers(0, 6, anzahl)

    def festhalten(t):
        welt[:, t] = w.gitter.reshape(anzahl, -1)
        karte[:, t] = w.karte.reshape(anzahl, -1)
        pos[:, t] = w.pos[:, 0] * GROESSE + w.pos[:, 1]
        schl[:, t] = w.schluessel

    for t in range(T):
        festhalten(t)
        gueltig[:, t] = ~w.fertig
        # Zufall mit Gewohnheit: meist dieselbe Richtung weiter, damit der Agent weiter kommt.
        neu = rng.integers(0, 6, anzahl)
        weiter = (letzte < 4) & (rng.random(anzahl) < 0.7)
        a = np.where(weiter, letzte, neu)
        # Ein Teil der Welten folgt zwischendurch dem Planer (Werkzeug), damit auch Schlüssel,
        # Türen und das Ziel in der Erfahrung vorkommen. Dazwischen gibt es Zufallsstücke.
        for i in np.flatnonzero(mit_plan & ~w.fertig):
            if not vorrat[i]:
                if rng.random() < 0.5:
                    vorrat[i] = list(plan(w.gitter[i], w.pos[i], w.schluessel[i]) or [])
                    vorrat[i] = vorrat[i][:int(rng.integers(3, 30))]
                if not vorrat[i]:
                    vorrat[i] = list(rng.integers(0, 6, int(rng.integers(1, 7))))
            a[i] = vorrat[i].pop(0)
        aktion[:, t] = a
        letzte = a
        r, e = w.schritt(a)
        belohnung[:, t] = r
        ende[:, t] = e
    festhalten(T)
    return welt, karte, pos, schl, aktion, belohnung, ende, gueltig


SCHLUESSEL_DATEN = ["welt", "karte", "pos", "schl", "aktion", "belohnung", "ende", "gueltig"]


def erfahrung_sammeln(anzahl, seed=0, anteil_plan=0.6, prozesse=8):
    """`anzahl` Episoden zu je bis zu 100 Schritten, verteilt auf mehrere CPU-Kerne."""
    stuecke = max(1, min(prozesse, anzahl // 50))
    groessen = [anzahl // stuecke + (i < anzahl % stuecke) for i in range(stuecke)]
    seeds = np.random.default_rng(seed).integers(0, 2**63, stuecke)
    auftraege = [(g, int(s), anteil_plan) for g, s in zip(groessen, seeds)]
    if stuecke == 1:
        teile = [_sammeln_teil(auftraege[0])]
    else:
        with ProcessPoolExecutor(stuecke) as pool:
            teile = list(pool.map(_sammeln_teil, auftraege))
    return {k: np.concatenate([t[i] for t in teile]) for i, k in enumerate(SCHLUESSEL_DATEN)}


def erfahrung_laden(pfad, anzahl, seed, protokoll=print):
    pfad = Path(pfad)
    if pfad.exists():
        d = np.load(pfad)
        if len(d["welt"]) >= anzahl:
            return {k: d[k][:anzahl] for k in SCHLUESSEL_DATEN}
    t = time.time()
    protokoll(f"Sammle {anzahl} Episoden Erfahrung …")
    d = erfahrung_sammeln(anzahl, seed)
    np.savez_compressed(pfad, **d)
    protokoll(f"  fertig in {time.time() - t:.0f} s, {int(d['gueltig'].sum()):,} Schritte".replace(",", "."))
    return d


def ereignisse(d):
    """Wie oft kommt was in der Erfahrung vor? Für das Protokoll."""
    g = d["gueltig"]
    welt = d["welt"].astype(np.int64)
    geaendert = (welt[:, 1:] != welt[:, :-1]).any(-1) & g
    return {
        "Schritte": int(g.sum()),
        "Welt verändert (Kiste, Schlüssel, Tür)": int(geaendert.sum()),
        "Ziel erreicht": int(((d["belohnung"] == 1) & g).sum()),
        "in Falle": int(((d["belohnung"] == -1) & g).sum()),
    }


# ---------------------------------------------------------------------------
# Das Modell
# ---------------------------------------------------------------------------

class Weltmodell(nn.Module):
    def __init__(self, d=128, bloecke=2, block="attention", ziel="welt"):
        """`ziel`: "welt" sagt die wahren Feldtypen voraus (Rauschfelder zählen nicht), "karte" das, was
        der Agent sehen wird, einschließlich des Flackerns. Das braucht die Neugier (Stufe 3): Nur so
        weiß das Modell, dass ein Rauschfeld unvorhersagbar ist."""
        super().__init__()
        self.ziel = ziel
        self.konfig = {"d": d, "bloecke": bloecke, "block": block}
        if ziel != "welt":
            self.konfig["ziel"] = ziel
        self.zeichen = nn.Embedding(ZEICHEN, d)
        self.position = nn.Parameter(torch.randn(FELDER, d) * 0.02)
        self.agent = nn.Parameter(torch.randn(d) * 0.02)
        self.schluessel = nn.Embedding(4, d)
        self.handlung = nn.Embedding(6, d)
        self.uebergang = nn.ModuleList([BLOECKE[block](d, FELDER) for _ in range(bloecke)])
        self.norm_ein = nn.LayerNorm(d)
        self.norm_aus = nn.LayerNorm(d)
        self.kopf_typ = nn.Linear(d, TYPEN if ziel == "welt" else ZEICHEN)
        self.kopf_agent = nn.Linear(d, 1)
        self.kopf_schluessel = nn.Linear(d, 4)
        self.kopf_belohnung = nn.Linear(d, 3)  # −1, 0, +1
        self.kopf_ende = nn.Linear(d, 2)

    def anzahl_parameter(self):
        return sum(p.numel() for p in self.parameters())

    def kodieren(self, karte, pos, schluessel):
        """Karte (B, 121) Zeichen, pos (B,) Feldnummer, schluessel (B,) → latenter Zustand (B, 121, d)."""
        h = self.zeichen(karte) + self.position
        h = h + F.one_hot(pos, FELDER).unsqueeze(-1).to(h.dtype) * self.agent
        h = h + self.schluessel(schluessel).unsqueeze(1)
        return self.norm_ein(h)

    def schritt(self, h, aktion):
        """Ein Schritt im Kopf: latenter Zustand und Handlung → nächster latenter Zustand."""
        h = h + self.handlung(aktion).unsqueeze(1)
        for blk in self.uebergang:
            h = blk(h)
        return self.norm_aus(h)

    def lesen(self, h):
        """Was steht im latenten Zustand? Feldtypen, Position, Schlüssel, Belohnung, Ende (alles Logits)."""
        agent = self.kopf_agent(h).squeeze(-1)
        # Schlüssel, Belohnung und Ende hängen vom Feld des Agenten ab: dort hinschauen.
        gewicht = agent.softmax(-1).unsqueeze(-1)
        dort = (gewicht * h).sum(1) + h.mean(1)
        return {"typ": self.kopf_typ(h), "agent": agent, "schluessel": self.kopf_schluessel(dort),
                "belohnung": self.kopf_belohnung(dort), "ende": self.kopf_ende(dort)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _auf_geraet(d, geraet):
    """Die Erfahrung bleibt klein (int8/int16) auf der GPU, erst die gezogenen Ausschnitte werden int64."""
    return {k: torch.as_tensor(v, device=geraet) for k, v in d.items()}


def fenster_ziehen(d, anzahl, laenge, rng, geraet):
    """Zufällige Ausschnitte: Startzustand und die nächsten `laenge` Handlungen samt echter Folgen."""
    E, T = d["gueltig"].shape
    e = torch.as_tensor(rng.integers(0, E, anzahl), device=geraet)
    # Startpunkt nur dort, wo die Episode noch läuft
    laeufe = d["gueltig"][e].sum(1)  # gültige Schritte sind immer der Anfang der Episode
    t = (torch.as_tensor(rng.random(anzahl), device=geraet) * laeufe).long()
    idx = t.unsqueeze(1) + torch.arange(laenge + 1, device=geraet)
    idx = idx.clamp(max=T)
    idx_a = idx[:, :-1].clamp(max=T - 1)
    gueltig = d["gueltig"][e.unsqueeze(1), idx_a] & (idx[:, :-1] < T)
    f = {
        "karte": d["karte"][e, t], "pos": d["pos"][e, t], "schl": d["schl"][e, t],
        "welt0": d["welt"][e, t],
        "aktion": d["aktion"][e.unsqueeze(1), idx_a],
        "welt": d["welt"][e.unsqueeze(1), idx[:, 1:]],
        "karte_n": d["karte"][e.unsqueeze(1), idx[:, 1:]],
        "pos_n": d["pos"][e.unsqueeze(1), idx[:, 1:]],
        "schl_n": d["schl"][e.unsqueeze(1), idx[:, 1:]],
        "belohnung": d["belohnung"][e.unsqueeze(1), idx_a] + 1,
        "ende": d["ende"][e.unsqueeze(1), idx_a],
    }
    f = {k: v.long() for k, v in f.items()}
    f["gueltig"] = gueltig
    f["e"], f["t"] = e, t
    return f


def verlust(modell, f):
    h = modell.kodieren(f["karte"], f["pos"], f["schl"])
    if modell.ziel == "karte":
        bekannt, ziel = f["karte"] != UNBEKANNT, f["karte_n"]
    else:
        bekannt, ziel = (f["karte"] != UNBEKANNT) & (f["welt0"] != RAUSCHEN), f["welt"]  # Rauschen: unvorhersagbar
    gesamt = 0.0
    for j in range(f["aktion"].shape[1]):
        h = modell.schritt(h, f["aktion"][:, j])
        aus = modell.lesen(h)
        m = f["gueltig"][:, j].float()
        if m.sum() == 0:
            break
        zelle = F.cross_entropy(aus["typ"].transpose(1, 2), ziel[:, j], reduction="none")
        zelle = (zelle * bekannt).sum(1) / bekannt.sum(1).clamp(min=1)
        teil = (zelle + F.cross_entropy(aus["agent"], f["pos_n"][:, j], reduction="none")
                + F.cross_entropy(aus["schluessel"], f["schl_n"][:, j], reduction="none")
                + F.cross_entropy(aus["belohnung"], f["belohnung"][:, j], reduction="none")
                + F.cross_entropy(aus["ende"], f["ende"][:, j], reduction="none"))
        gesamt = gesamt + (teil * m).sum() / m.sum().clamp(min=1)
    return gesamt / f["aktion"].shape[1]


def trainieren(daten, laeufe=4000, batch=256, laenge=8, d=128, bloecke=2, block="attention", lernrate=1e-3,
               geraet="cpu", seed=0, protokoll=print, pruefen=None, alle=500, ziel="welt", bootstrap=False,
               modell=None):
    """`bootstrap`: nur eine zufällige Auswahl der Episoden (mit Zurücklegen), je nach Seed eine andere.
    So sehen die Mitglieder eines Ensembles verschiedene Erfahrung. `modell`: weitertrainieren statt neu."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if bootstrap:
        auswahl = rng.integers(0, len(daten["gueltig"]), len(daten["gueltig"]))
        daten = {k: v[auswahl] for k, v in daten.items()}
    modell = (modell or Weltmodell(d, bloecke, block, ziel)).to(geraet).train()
    dg = _auf_geraet(daten, geraet)
    opt = torch.optim.AdamW(modell.parameters(), lr=lernrate, weight_decay=0.01)
    plan_lr = torch.optim.lr_scheduler.OneCycleLR(opt, lernrate, total_steps=laeufe, pct_start=0.05)
    start = time.time()
    for lauf in range(1, laeufe + 1):
        f = fenster_ziehen(dg, batch, laenge, rng, geraet)
        loss = verlust(modell, f)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modell.parameters(), 1.0)
        opt.step()
        plan_lr.step()
        if lauf % alle == 0 or lauf == laeufe:
            zusatz = pruefen(modell) if pruefen else ""
            protokoll(f"Lauf {lauf:5d}  Verlust {loss.item():.4f}  {zusatz} ({time.time() - start:.0f} s)")
    return modell


def speichern(modell, pfad, info=None):
    torch.save({"konfig": modell.konfig, "gewichte": modell.state_dict(), "info": info or {}}, pfad)


def laden(pfad, geraet="cpu"):
    z = torch.load(pfad, map_location=geraet, weights_only=True)
    m = Weltmodell(**z["konfig"]).to(geraet)
    m.load_state_dict(z["gewichte"])
    return m.eval()


# ---------------------------------------------------------------------------
# Messen: Wie weit trägt das Vorausdenken?
# ---------------------------------------------------------------------------

@torch.no_grad()
def vorausdenken(modell, daten, horizont=20, anzahl=4000, seed=1, geraet="cpu", ueber_zeichen=False, stillstand=False):
    """Vom Startzustand aus `horizont` Schritte im Kopf vorausrechnen und nach jedem Schritt vergleichen.

    - `ueber_zeichen`: nach jedem Schritt die Vorhersage ablesen und neu kodieren, statt im latenten
      Raum zu bleiben (zum Vergleich).
    - `stillstand`: kein Modell, Vorhersage "es passiert nichts" (Untergrenze).

    Rückgabe pro Schritt j: Anteil richtig für Position, Schlüssel, veränderte Felder, ganze bekannte
    Karte, Belohnung bei Ereignissen und Fehlalarme.
    """
    rng = np.random.default_rng(seed)
    dg = _auf_geraet(daten, geraet)
    f = fenster_ziehen(dg, anzahl, horizont, rng, geraet)
    bekannt = (f["karte"] != UNBEKANNT) & (f["welt0"] != RAUSCHEN)
    if not stillstand:
        h = modell.kodieren(f["karte"], f["pos"], f["schl"])
    karte = f["karte"].clone()
    zeilen = []
    for j in range(horizont):
        m = f["gueltig"][:, j]
        if stillstand:
            typ, pos, schl = f["welt0"], f["pos"], f["schl"]
            bel = torch.ones_like(pos)
        else:
            h = modell.schritt(h, f["aktion"][:, j])
            aus = modell.lesen(h)
            typ, pos = aus["typ"].argmax(-1), aus["agent"].argmax(-1)
            schl, bel = aus["schluessel"].argmax(-1), aus["belohnung"].argmax(-1)
            if ueber_zeichen:
                karte = torch.where(bekannt, typ, karte)
                h = modell.kodieren(karte, pos, schl)
        welt = f["welt"][:, j]
        geaendert = bekannt & (welt != f["welt0"])
        richtig = typ == welt
        ereignis = m & (f["belohnung"][:, j] != 1)
        ruhig = m & (f["belohnung"][:, j] == 1)
        zeilen.append({
            "schritt": j + 1,
            "anzahl": int(m.sum()),
            "position": (pos == f["pos_n"][:, j])[m].float().mean().item(),
            "schluessel": (schl == f["schl_n"][:, j])[m].float().mean().item(),
            "veraendert": (richtig & geaendert)[m].sum().item() / max(1, geaendert[m].sum().item()),
            "karte": ((richtig | ~bekannt).all(1))[m].float().mean().item(),
            "ereignis": (bel == f["belohnung"][:, j])[ereignis].float().mean().item() if ereignis.any() else float("nan"),
            "fehlalarm": (bel != 1)[ruhig].float().mean().item(),
        })
    return zeilen
