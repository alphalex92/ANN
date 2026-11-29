import numpy as np
import torch

from gitterwelt.welt import (BODEN, FALLE, KISTE, RAUSCHEN, RAUSCHEN_B, SCHLUESSEL, TUER, UNBEKANNT, WAND, ZIEL,
                             Welten, plan)
from gitterwelt.weltmodell import (Weltmodell, erfahrung_sammeln, fenster_ziehen, laden, speichern, verlust,
                                   vorausdenken, _auf_geraet)


def _leere_welt(gitter, pos):
    """Eine einzelne Welt mit vorgegebenem Gitter (Rand ist Wand)."""
    w = Welten(1, np.random.default_rng(0))
    w.gitter[0] = gitter
    w.pos[0] = pos
    w.karte[:] = UNBEKANNT
    w._hinsehen()
    return w


def _rahmen():
    g = np.zeros((11, 11), np.int64)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = WAND
    return g


def test_erzeugte_welten_sind_mit_dem_plan_loesbar():
    w = Welten(100, np.random.default_rng(1))
    for i in range(len(w)):
        p = plan(w.gitter[i], w.pos[i])
        assert p is not None
        einzel = _leere_welt(w.gitter[i].copy(), w.pos[i].copy())
        for a in p:
            r, e = einzel.schritt([a])
        assert r[0] == 1 and e[0]


def test_kiste_wird_geschoben_und_bleibt_an_der_wand_haengen():
    g = _rahmen()
    g[5, 6] = KISTE
    w = _leere_welt(g, (5, 5))
    w.schritt([1])  # rechts: Kiste rutscht auf (5, 7)
    assert tuple(w.pos[0]) == (5, 6) and w.gitter[0, 5, 7] == KISTE
    for _ in range(5):
        w.schritt([1])
    assert w.gitter[0, 5, 9] == KISTE and tuple(w.pos[0]) == (5, 8)  # an der Wand ist Schluss


def test_schluessel_oeffnet_nur_die_tuer_seiner_farbe():
    g = _rahmen()
    g[5, 4] = SCHLUESSEL  # rot
    g[5, 6] = TUER + 1  # grün
    g[4, 5] = TUER  # rot
    w = _leere_welt(g, (5, 4))
    w.schritt([4])
    assert w.schluessel[0] == 1 and w.gitter[0, 5, 4] == BODEN
    w.schritt([1])
    w.schritt([5])
    assert w.gitter[0, 5, 6] == TUER + 1  # grüne Tür bleibt zu
    assert w.gitter[0, 4, 5] == BODEN and w.schluessel[0] == 0  # rote ist offen, Schlüssel verbraucht


def test_ziel_und_falle_beenden_die_episode():
    g = _rahmen()
    g[5, 6], g[5, 4] = ZIEL, FALLE
    w = Welten(2, np.random.default_rng(0))
    for i in range(2):
        w.gitter[i] = g
        w.pos[i] = (5, 5)
    r, e = w.schritt(np.array([1, 3]))
    assert list(r) == [1, -1] and e.all()
    r, e = w.schritt(np.array([3, 1]))  # danach passiert nichts mehr
    assert list(r) == [0, 0] and tuple(w.pos[0]) == (5, 6)


def test_karte_zeigt_nur_was_gesehen_wurde_und_rauschen_flackert():
    g = _rahmen()
    g[5, 6] = RAUSCHEN
    w = _leere_welt(g, (5, 5))
    bekannt = w.karte[0] != UNBEKANNT
    assert bekannt.sum() == 25 and bekannt[3:8, 3:8].all()
    gesehen = set()
    for _ in range(30):
        w.schritt([4])  # aufheben ohne Schlüssel: nichts passiert, nur hinsehen
        gesehen.add(int(w.karte[0, 5, 6]))
    assert gesehen == {RAUSCHEN, RAUSCHEN_B}


def test_weltmodell_lernt_und_laesst_sich_speichern(tmp_path):
    d = erfahrung_sammeln(60, seed=0, prozesse=1)
    assert d["gueltig"].any() and d["welt"].shape[1] == 101
    torch.manual_seed(0)
    m = Weltmodell(d=32, bloecke=1)
    dg = _auf_geraet(d, "cpu")
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    erst = None
    for _ in range(30):
        loss = verlust(m, fenster_ziehen(dg, 32, 4, rng, "cpu"))
        erst = erst or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < erst
    pfad = tmp_path / "wm.pt"
    speichern(m, pfad)
    m2 = laden(pfad)
    a = vorausdenken(m.eval(), d, horizont=3, anzahl=20)
    b = vorausdenken(m2, d, horizont=3, anzahl=20)
    vergleich = lambda z: [(r["position"], r["veraendert"], r["karte"], r["fehlalarm"]) for r in z]
    assert vergleich(a) == vergleich(b) and len(a) == 3
    still = vorausdenken(None, d, horizont=3, anzahl=20, stillstand=True)
    assert still[0]["veraendert"] == 0


def test_rendite_ist_abgezinst_und_endet_mit_der_episode():
    from gitterwelt.wert import renditen
    belohnung = np.array([[0, 0, 1, 0]])
    gueltig = np.array([[True, True, True, False]])
    g = renditen(belohnung, gueltig, gamma=0.5)
    assert np.allclose(g[0], [0.25, 0.5, 1.0, 0.0, 0.0])


def test_volle_sicht_loest_alles_und_der_planer_handelt_gueltig():
    from gitterwelt.planen import Planend, Planer, VolleSicht, Zufall, spielen
    from gitterwelt.wert import WertNetz
    z = spielen(VolleSicht(), anzahl=20, portion=10)
    assert z["erfolg"] == 1.0 and z["sackgasse"] == 0.0
    assert spielen(Zufall(), anzahl=20, portion=10)["erfolg"] < 1.0
    torch.manual_seed(0)
    wm, v = Weltmodell(d=16, bloecke=1, block="mixer"), WertNetz(d=16)
    agent = Planend(Planer(wm, v, kandidaten=4, tiefe=3), "klein", metakognition=True, werkzeug=True)
    w = Welten(3, np.random.default_rng(5))
    agent.zuruecksetzen(3)
    for _ in range(5):
        a = agent(w)
        assert a.shape == (3,) and ((0 <= a) & (a < 6)).all()
        w.schritt(a)
    assert agent.planer.rechenschritte > 0


def test_erkunder_handelt_und_sammelt_erfahrung_im_richtigen_format():
    from gitterwelt.neugier import Erkunder, ErkunderAgent, erkunden
    torch.manual_seed(0)
    modelle = [Weltmodell(d=16, bloecke=1, block="mixer", ziel="karte") for _ in range(2)]
    agent = ErkunderAgent(Erkunder(modelle, kandidaten=4, tiefe=3, ueberraschung=0.1, uneinigkeit=1.0))
    z, d = erkunden(agent, anzahl=4, portion=2, sammeln=True)
    assert 0 < z["aufgedeckt"] <= 1 and len(agent.planer.signale["uneinigkeit"]) > 0
    assert d["welt"].shape == (4, 101, 121) and d["aktion"].shape == (4, 100)
    # Die gesammelte Erfahrung lässt sich direkt zum Lernen verwenden
    m = modelle[0]
    loss = verlust(m, fenster_ziehen(_auf_geraet(d, "cpu"), 8, 4, np.random.default_rng(0), "cpu"))
    assert torch.isfinite(loss)
