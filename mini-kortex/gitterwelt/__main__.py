"""Kommandozeile: python -m gitterwelt [--geraet auto|cpu|cuda] zeigen | trainieren | auswerten"""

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
                   block=args.block, geraet=args.geraet, seed=args.seed, pruefen=pruefen)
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
    t.add_argument("--modell", help="anderer Dateiname")
    t.set_defaults(f=befehl_trainieren)

    a = sub.add_parser("auswerten", help="wie weit trägt das Vorausdenken im Kopf?")
    a.add_argument("--episoden", type=int, default=20_000)
    a.add_argument("--block", choices=["attention", "mixer"], default="attention")
    a.add_argument("--modell")
    a.add_argument("--horizont", type=int, default=20)
    a.add_argument("--json")
    a.set_defaults(f=befehl_auswerten)

    args = p.parse_args()
    args.geraet = geraet_waehlen(args.geraet)
    args.f(args)


if __name__ == "__main__":
    main()
