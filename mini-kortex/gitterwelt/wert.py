"""Das Wertsystem, erster Teil: Wie gut ist dieser Zustand?

Ein kleines Wert-Netz liest den latenten Zustand des Weltmodells und schätzt, wie viel Belohnung
von hier aus noch zu erwarten ist (abgezinst mit gamma pro Schritt): nah am Ziel mit dem richtigen
Schlüssel in der Hand ist viel, neben einer Falle oder hinter einer festgeschobenen Kiste wenig.

Gelernt wird aus der gesammelten Erfahrung (Monte-Carlo-Rendite): Für jeden Zustand ist bekannt, was
danach tatsächlich passiert ist. Das Wert-Netz lernt dabei nicht nur auf kodierten Karten, sondern
auch auf Zuständen, die das Weltmodell im Kopf vorausgerechnet hat. Genau dort braucht es der
Planer: am Ende eines Gedankengangs.

Einschränkung: Die Rendite ist die des Verhaltens, mit dem die Erfahrung gesammelt wurde (teils
Zufall, teils Planer-Stücke). Das Wert-Netz lernt also "wie gut ist es hier für diesen Agenten",
nicht "wie gut wäre es bestenfalls". Für eine Rangfolge der Zustände reicht das meist.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_kortex.modell import BLOECKE

from .welt import FELDER
from .weltmodell import _auf_geraet, fenster_ziehen

GAMMA = 0.97


def renditen(belohnung, gueltig, gamma=GAMMA):
    """Abgezinste Rendite pro Zustand, (E, T+1). Nach dem Ende einer Episode ist sie 0."""
    E, T = belohnung.shape
    g = np.zeros((E, T + 1), np.float32)
    for t in range(T - 1, -1, -1):
        g[:, t] = gueltig[:, t] * (belohnung[:, t] + gamma * g[:, t + 1])
    return g


class WertNetz(nn.Module):
    def __init__(self, d=128, block="mixer"):
        super().__init__()
        self.konfig = {"d": d, "block": block}
        self.block = BLOECKE[block](d, FELDER)
        self.agent = nn.Linear(d, 1)
        self.kopf = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, h):
        h = self.block(h)
        gewicht = self.agent(h).softmax(1)
        dort = (gewicht * h).sum(1) + h.mean(1)
        return torch.tanh(self.kopf(dort)).squeeze(-1)


def trainieren(weltmodell, daten, laeufe=3000, batch=256, laenge=16, lernrate=1e-3, gamma=GAMMA, geraet="cpu",
               seed=0, protokoll=print, alle=500):
    """Wert-Netz auf kodierten und vorausgerechneten Zuständen; das Weltmodell bleibt fest."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    weltmodell.eval().requires_grad_(False)
    wert = WertNetz(weltmodell.konfig["d"], weltmodell.konfig["block"]).to(geraet)
    dg = _auf_geraet(daten, geraet)
    g = torch.as_tensor(renditen(daten["belohnung"], daten["gueltig"], gamma), device=geraet)
    opt = torch.optim.AdamW(wert.parameters(), lr=lernrate, weight_decay=0.01)
    plan_lr = torch.optim.lr_scheduler.OneCycleLR(opt, lernrate, total_steps=laeufe, pct_start=0.05)
    T = daten["gueltig"].shape[1]
    start = time.time()
    for lauf in range(1, laeufe + 1):
        f = fenster_ziehen(dg, batch, laenge, rng, geraet)
        with torch.no_grad():
            h = weltmodell.kodieren(f["karte"], f["pos"], f["schl"])
            zustaende, masken, ziele = [h], [torch.ones_like(f["gueltig"][:, 0])], [g[f["e"], f["t"]]]
            for j in range(laenge):
                h = weltmodell.schritt(h, f["aktion"][:, j])
                zustaende.append(h)
                masken.append(f["gueltig"][:, j])
                ziele.append(g[f["e"], (f["t"] + j + 1).clamp(max=T)])
        loss = 0.0
        for h, m, z in zip(zustaende, masken, ziele):
            m = m.float()
            loss = loss + ((wert(h) - z) ** 2 * m).sum() / m.sum().clamp(min=1)
        loss = loss / len(zustaende)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan_lr.step()
        if lauf % alle == 0 or lauf == laeufe:
            protokoll(f"Lauf {lauf:5d}  Verlust {loss.item():.4f}  ({time.time() - start:.0f} s)")
    return wert.eval()


def speichern(wert, pfad):
    torch.save({"konfig": wert.konfig, "gewichte": wert.state_dict()}, pfad)


def laden(pfad, geraet="cpu"):
    z = torch.load(pfad, map_location=geraet, weights_only=True)
    w = WertNetz(**z["konfig"]).to(geraet)
    w.load_state_dict(z["gewichte"])
    return w.eval()
