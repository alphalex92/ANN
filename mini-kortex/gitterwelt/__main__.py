"""Kommandozeile: python -m gitterwelt [--geraet auto|cpu|cuda] zeigen | trainieren | auswerten | wert | planen | erkunden | selbst"""

import argparse
import json
from pathlib import Path

import numpy as np

from mini_kortex.__main__ import geraet_waehlen

from .welt import HANDLUNGEN, Welten, plan
from .weltmodell import erfahrung_laden, ereignisse, laden, speichern, trainieren, vorausdenken

ERFAHRUNG = Path("gitterwelt_erfahrung.npz")
TEST = Path("gitterwelt_test.npz")


def modellpfad(block):
    return Path("gitterwelt_weltmodell.pt" if block == "attention" else f"gitterwelt_weltmodell_{block}.pt")


def befehl_zeigen(args):
    """Eine Welt, der Plan des Werkzeugs, und wie die Karte des Agenten unterwegs wächst."""
    w = Welten(1, np.random.default_rng(args.seed))
    p = plan(w.gitter[0], w.pos[0])
    print("Die Welt (der Agent @ sieht nur 5×5 Felder um sich):\n")
    print(w.als_text(0))
    print(f"\nPlan des Werkzeugs ({len(p)} Schritte): {' '.join(HANDLUNGEN[a] for a in p)}\n")
    for i, a in enumerate(p, 1):
        r, e = w.schritt([a])
        if i in (len(p) // 2, len(p)):
            print(f"Karte des Agenten nach {i} Schritten:\n{w.als_text(0, karte=True)}\n")
    print("Belohnung" if r[0] == 1 else "kein Ziel?", int(r[0]))


def _daten(args):
    d = erfahrung_laden(ERFAHRUNG, args.episoden, seed=0)
    te = erfahrung_laden(TEST, 1000, seed=1)
    return d, te


def befehl_trainieren(args):
    d, te = _daten(args)
    for k, v in ereignisse(d).items():
        print(f"  {k}: " + f"{v:,}".replace(",", "."))

    def pruefen(m):
        z = {r["schritt"]: r for r in vorausdenken(m.eval(), te, horizont=10, anzahl=1000, geraet=args.geraet)}
        m.train()
        return (f"Position nach 1/10: {z[1]['position']:.1%} / {z[10]['position']:.1%}  "
                f"veränderte Felder nach 1/10: {z[1]['veraendert']:.1%} / {z[10]['veraendert']:.1%}")

    m = trainieren(d, laeufe=args.laeufe, batch=args.batch, laenge=args.laenge, d=args.d, bloecke=args.bloecke,
                   block=args.block, geraet=args.geraet, seed=args.seed, pruefen=pruefen, ziel=args.ziel,
                   bootstrap=args.bootstrap)
    print(f"{m.anzahl_parameter():,} Parameter".replace(",", "."))
    pfad = Path(args.modell) if args.modell else modellpfad(args.block)
    speichern(m, pfad, info={"laenge": args.laenge, "laeufe": args.laeufe, "episoden": args.episoden})
    print(f"Gespeichert in {pfad}")


def befehl_auswerten(args):
    _, te = _daten(args)
    m = laden(args.modell or modellpfad(args.block), geraet=args.geraet)
    spalten = [("position", "Position"), ("schluessel", "Schlüssel"), ("veraendert", "veränderte Felder"),
               ("karte", "ganze Karte"), ("ereignis", "Ziel/Falle erkannt"), ("fehlalarm", "Fehlalarme")]
    ergebnis = {}
    for name, kw in [("im latenten Raum", {}), ("über Zeichen", {"ueber_zeichen": True}),
                     ("Stillstand (nichts passiert)", {"stillstand": True})]:
        z = vorausdenken(m, te, horizont=args.horizont, anzahl=4000, geraet=args.geraet, **kw)
        ergebnis[name] = z
        print(f"\n{name}:")
        print(f"  {'Schritte voraus':>15}" + "".join(f"{titel:>20}" for _, titel in spalten))
        for r in z:
            if r["schritt"] in (1, 2, 5, 10, 15, 20, 30, 40) and r["schritt"] <= args.horizont:
                print(f"  {r['schritt']:>15}" + "".join(f"{r[k]:>20.1%}" for k, _ in spalten))
    if args.json:
        Path(args.json).write_text(json.dumps(ergebnis, ensure_ascii=False, indent=1))
        print(f"\nErgebnisse als JSON in {args.json}")


def befehl_wert(args):
    from . import wert as W
    d, _ = _daten(args)
    wm = laden(args.weltmodell, geraet=args.geraet)
    v = W.trainieren(wm, d, laeufe=args.laeufe, geraet=args.geraet)
    W.speichern(v, args.wert)
    print(f"Gespeichert in {args.wert}")


def befehl_planen(args):
    from . import wert as W
    from .planen import Planend, Planer, VolleSicht, Zufall, spielen
    wm = laden(args.weltmodell, geraet=args.geraet)
    v = W.laden(args.wert, geraet=args.geraet)
    k = args.kandidaten

    def planend(name, **kw):
        tiefe, neugier = kw.pop("tiefe", args.tiefe), kw.pop("neugier", args.neugier)
        return Planend(Planer(wm, v, kandidaten=k, tiefe=tiefe, neugier=neugier, geraet=args.geraet), name, **kw)

    agenten = {
        "zufall": lambda: Zufall(),
        "tiefe": lambda: [planend(f"Planer, {t} Schritt{'e' if t > 1 else ''} im Kopf", tiefe=t) for t in args.tiefen],
        "ohne_neugier": lambda: planend(f"Planer {args.tiefe}, ohne Neugier-Bonus", neugier=0.0),
        "metakognition": lambda: planend(f"Planer {args.tiefe} + Metakognition", metakognition=True),
        "werkzeug": lambda: planend(f"Planer {args.tiefe} + Werkzeug auf der Karte", werkzeug=True),
        "beides": lambda: planend(f"Planer {args.tiefe} + Metakognition + Werkzeug", metakognition=True,
                                  werkzeug=True),
        "voll": lambda: VolleSicht(),
    }
    print(f"{'Agent':<42} {'Ziel':>6} {'Falle':>6} {'verbaut':>8} {'Ø Schritte':>11} {'Rechnen/Schritt':>16} {'Zeit':>6}")
    ergebnisse = []
    for name in args.agenten:
        erzeugt = agenten[name]()
        for agent in erzeugt if isinstance(erzeugt, list) else [erzeugt]:
            z = spielen(agent, anzahl=args.anzahl, portion=args.portion)
            ergebnisse.append(z)
            print(f"{z['agent']:<42} {z['erfolg']:>6.1%} {z['falle']:>6.1%} {z['sackgasse']:>8.1%} "
                  f"{z['schritte_bei_erfolg']:>11.1f} {z['rechnen_pro_schritt']:>16,.0f} {z['sekunden']:>5.0f}s"
                  .replace(",", "."), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(ergebnisse, ensure_ascii=False, indent=1))
        print(f"Ergebnisse als JSON in {args.json}")


def befehl_erkunden(args):
    from .neugier import Erkunder, ErkunderAgent, erkunden
    from .planen import Zufall
    modelle = [laden(m, geraet=args.geraet) for m in args.modelle]

    def erkunder(name, **w):
        return ErkunderAgent(Erkunder(modelle, kandidaten=args.kandidaten, tiefe=args.tiefe, geraet=args.geraet,
                                      name=name, **w))

    k, u, n = args.karte, args.ueberraschung, args.uneinigkeit
    agenten = {
        "zufall": lambda: Zufall(),
        "karte": lambda: erkunder("Kartenbonus", karte=k),
        "ueberraschung": lambda: erkunder("Überraschung", karte=0.0, ueberraschung=u),
        "uneinigkeit": lambda: erkunder("Uneinigkeit", karte=0.0, uneinigkeit=n),
        "karte_ueberraschung": lambda: erkunder("Kartenbonus + Überraschung", karte=k, ueberraschung=u),
        "karte_uneinigkeit": lambda: erkunder("Kartenbonus + Uneinigkeit", karte=k, uneinigkeit=n),
    }
    spalten = [("aufgedeckt", "aufgedeckt"), ("ziel_gesehen", "Ziel gesehen"), ("schluessel", "Schlüssel"),
               ("tuer", "Tür auf"), ("kiste", "Kiste"), ("falle", "Falle"), ("ziel", "Ziel betreten"),
               ("rauschen", "Rauschen in Sicht")]
    print(f"{'Agent':<30}" + "".join(f"{t:>14}" for _, t in spalten) + f"{'Zeit':>7}")
    ergebnisse = []
    for name in args.agenten:
        agent = agenten[name]()
        z = erkunden(agent, anzahl=args.anzahl, portion=args.portion)
        if hasattr(agent, "planer") and hasattr(agent.planer, "signale"):
            z["signal_ueberraschung"] = float(np.mean(agent.planer.signale["ueberraschung"]))
            z["signal_uneinigkeit"] = float(np.mean(agent.planer.signale["uneinigkeit"]))
        ergebnisse.append(z)
        print(f"{z['agent']:<30}" + "".join(f"{z[s]:>14.1%}" for s, _ in spalten) + f"{z['sekunden']:>6.0f}s",
              flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(ergebnisse, ensure_ascii=False, indent=1))
        print(f"Ergebnisse als JSON in {args.json}")


def befehl_selbst(args):
    """Stufe 3c: Weltmodelle nur aus eigener Erfahrung, ohne Werkzeug. Danach: Wie gut sagen sie voraus,
    und wie gut plant ein Agent damit?"""
    from . import wert as W
    from .neugier import selbst_lernen
    from .planen import Planend, Planer, spielen
    from .weltmodell import speichern as wm_speichern
    name = args.name or ("zufall" if args.zufall else "neugierig")
    modelle, daten, verlauf = selbst_lernen(runden=args.runden, episoden=args.episoden,
                                            start_episoden=args.start_episoden, neugierig=not args.zufall,
                                            geraet=args.geraet, seed=args.seed, protokoll=print)
    for k, m in enumerate(modelle):
        wm_speichern(m, f"selbst_{name}_{k}.pt")
    te = erfahrung_laden(TEST, 1000, seed=1)
    z = {r["schritt"]: r for r in vorausdenken(modelle[0], te, horizont=20, anzahl=4000, geraet=args.geraet)}
    vorhersage = {s: {k: z[s][k] for k in ("position", "veraendert", "karte", "ereignis")} for s in (1, 5, 10, 20)}
    print("Vorhersage auf den Testwelten (Mitglied 0):", vorhersage)
    v = W.trainieren(modelle[0], daten, laeufe=args.wert_laeufe, geraet=args.geraet, protokoll=lambda *_: None)
    planer = Planend(Planer(modelle[0], v, kandidaten=256, tiefe=8, geraet=args.geraet), f"Planer 8 ({name})")
    p = spielen(planer, anzahl=args.anzahl)
    print("Planen mit diesem Weltmodell:", p)
    if args.json:
        Path(args.json).write_text(json.dumps({"verlauf": verlauf, "vorhersage": vorhersage, "planen": p},
                                              ensure_ascii=False, indent=1))
        print(f"Ergebnisse als JSON in {args.json}")


def main():
    p = argparse.ArgumentParser(prog="python -m gitterwelt", description=__doc__)
    p.add_argument("--geraet", choices=["auto", "cpu", "cuda"], default="auto")
    sub = p.add_subparsers(dest="befehl", required=True)

    z = sub.add_parser("zeigen", help="eine Welt, den Plan des Werkzeugs und die Karte des Agenten zeigen")
    z.add_argument("--seed", type=int, default=0)
    z.set_defaults(f=befehl_zeigen)

    t = sub.add_parser("trainieren", help="Erfahrung sammeln und das Weltmodell trainieren")
    t.add_argument("--episoden", type=int, default=20_000)
    t.add_argument("--laeufe", type=int, default=10_000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--laenge", type=int, default=8, help="so viele Schritte rechnet das Training im Kopf voraus")
    t.add_argument("--d", type=int, default=128)
    t.add_argument("--bloecke", type=int, default=2)
    t.add_argument("--block", choices=["attention", "mixer"], default="attention")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--ziel", choices=["welt", "karte"], default="welt",
                   help="karte: auch das sichtbare Flackern der Rauschfelder vorhersagen (für die Neugier)")
    t.add_argument("--bootstrap", action="store_true", help="zufällige Auswahl der Episoden, je nach Seed (Ensemble)")
    t.add_argument("--modell", help="anderer Dateiname")
    t.set_defaults(f=befehl_trainieren)

    a = sub.add_parser("auswerten", help="wie weit trägt das Vorausdenken im Kopf?")
    a.add_argument("--episoden", type=int, default=20_000)
    a.add_argument("--block", choices=["attention", "mixer"], default="attention")
    a.add_argument("--modell")
    a.add_argument("--horizont", type=int, default=20)
    a.add_argument("--json")
    a.set_defaults(f=befehl_auswerten)

    v = sub.add_parser("wert", help="Wert-Netz auf dem Weltmodell trainieren")
    v.add_argument("--episoden", type=int, default=20_000)
    v.add_argument("--weltmodell", default="gitterwelt_weltmodell_mixer16.pt")
    v.add_argument("--wert", default="gitterwelt_wert.pt")
    v.add_argument("--laeufe", type=int, default=3000)
    v.set_defaults(f=befehl_wert)

    pl = sub.add_parser("planen", help="Agenten in neuen Welten vergleichen: Zufall, Planer, Werkzeug")
    pl.add_argument("--episoden", type=int, default=20_000)
    pl.add_argument("--weltmodell", default="gitterwelt_weltmodell_mixer16.pt")
    pl.add_argument("--wert", default="gitterwelt_wert.pt")
    pl.add_argument("--agenten", nargs="+", default=["zufall", "tiefe", "ohne_neugier", "metakognition", "werkzeug",
                                                     "beides", "voll"])
    pl.add_argument("--tiefen", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    pl.add_argument("--kandidaten", type=int, default=256, help="Handlungsfolgen, die pro Schritt durchgespielt werden")
    pl.add_argument("--tiefe", type=int, default=8, help="Plantiefe der Varianten (Neugier, Metakognition, Werkzeug)")
    pl.add_argument("--neugier", type=float, default=0.01, help="Bonus pro Feld, das neu in Sicht käme")
    pl.add_argument("--anzahl", type=int, default=300, help="neue Welten pro Agent")
    pl.add_argument("--portion", type=int, default=150)
    pl.add_argument("--json")
    pl.set_defaults(f=befehl_planen)

    e = sub.add_parser("erkunden", help="Erkunden ohne Belohnung: Kartenbonus, Überraschung, Uneinigkeit")
    e.add_argument("--modelle", nargs="+", default=[f"ensemble_{i}.pt" for i in range(5)])
    e.add_argument("--agenten", nargs="+", default=["zufall", "karte", "ueberraschung", "uneinigkeit",
                                                    "karte_ueberraschung", "karte_uneinigkeit"])
    e.add_argument("--karte", type=float, default=0.01, help="Bonus pro Feld, das neu in Sicht käme")
    e.add_argument("--ueberraschung", type=float, default=0.1)
    e.add_argument("--uneinigkeit", type=float, default=1.0)
    e.add_argument("--kandidaten", type=int, default=128)
    e.add_argument("--tiefe", type=int, default=8)
    e.add_argument("--anzahl", type=int, default=300)
    e.add_argument("--portion", type=int, default=150)
    e.add_argument("--json")
    e.set_defaults(f=befehl_erkunden)

    se = sub.add_parser("selbst", help="Weltmodelle nur aus eigener, neugieriger Erfahrung (ohne Werkzeug)")
    se.add_argument("--runden", type=int, default=4)
    se.add_argument("--episoden", type=int, default=2000, help="neue Episoden pro Runde")
    se.add_argument("--start-episoden", type=int, default=2000, help="zufällige Episoden am Anfang")
    se.add_argument("--zufall", action="store_true", help="Vergleich: auch in den Runden nur zufällig laufen")
    se.add_argument("--name")
    se.add_argument("--seed", type=int, default=0)
    se.add_argument("--wert-laeufe", type=int, default=3000)
    se.add_argument("--anzahl", type=int, default=300, help="Welten für den Planungstest")
    se.add_argument("--json")
    se.set_defaults(f=befehl_selbst)

    args = p.parse_args()
    args.geraet = geraet_waehlen(args.geraet)
    args.f(args)


if __name__ == "__main__":
    main()
