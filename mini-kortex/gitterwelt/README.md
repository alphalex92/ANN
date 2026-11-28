# Gitterwelt: Weltmodell und Wertsystem

Sudoku braucht weder ein Weltmodell noch ein Wertsystem: Es gibt keine Handlungen, keine Zeit und
keine Belohnung. Die Gitterwelt ist Schritt 3 der Reihenfolge in [ARCHITEKTUR.md](../ARCHITEKTUR.md).
Sie ist eine kleine, selbst entworfene Welt, in der ein Agent handeln, planen und erkunden muss. Sie
verwendet Bausteine aus `mini_kortex` (Mixer- und Attention-Block) und läuft auf derselben GPU in
Minuten.

Der Plan hat vier Stufen:

1. **Weltmodell:** Kann ein Netz die Folgen von Handlungen im Kopf vorausrechnen? Wie weit? *(fertig)*
2. **Planen:** Löst ein Agent Schlüssel-Tür-Aufgaben besser, wenn er vorher im Weltmodell probiert?
   Wie oft schiebt er ohne Planen eine Kiste fest?
3. **Neugier:** Erkundet ein Agent ohne jede Belohnung sinnvoll? Fällt er auf das Rauschfeld herein?
4. **Schlaf und neue Physik:** Spart Träumen echte Erfahrung? Merkt das System, wenn sich die Regeln
   ändern (Eis, Teleporter)?

## Die Welt

[welt.py](welt.py), 11×11 Felder, jede Welt zufällig erzeugt und garantiert lösbar:

```
###########      #  Wand              r g b  Schlüssel
#..K..#...#      .  Boden             R G B  Türen
#..Z..#K..#      @  Agent             K      Kiste (schieben)
#.....#...#      Z  Ziel (+1)         x      Falle (−1)
#.....#...#      ~  Rauschfeld (flackert zufällig)
####R#~r@g#
#.....#...#
#.....#...#
#.....G...#
#.....#...#
###########
```

- **Handlungen:** hoch, rechts, runter, links, aufheben, benutzen.
- **Türen** öffnen nur mit dem Schlüssel gleicher Farbe, der Schlüssel ist danach verbraucht.
- **Kisten** lassen sich schieben, wenn dahinter Boden ist. Eine Kiste in der Ecke kommt nie wieder
  heraus. Manche Fehler sind also endgültig.
- **Ziel** +1, **Falle** −1, beides beendet die Episode, sonst ist nach 100 Schritten Schluss.
- **Teilweise Sicht:** Der Agent sieht nur 5×5 Felder um sich. Was er gesehen hat, merkt er sich in
  einer eigenen **Karte**.
- **Rauschfeld:** Eine Wand, die bei jedem Hinsehen zufällig hell oder dunkel erscheint. Niemand kann
  sie vorhersagen. Für Stufe 3 ist sie eine Falle für naive Neugier.
- **Werkzeug:** ein exakter Planer (Breitensuche über Position, gehaltenen Schlüssel, offene Türen).
  Er prüft beim Erzeugen, dass jede Welt lösbar ist. Später prüft er Pläne, so wie der Regelprüfer
  beim Sudoku Lösungen prüft.

Tausende Welten laufen gleichzeitig (numpy, Batch). 20.000 Episoden Erfahrung sammeln dauert 6 Sekunden.

```bash
python -m gitterwelt zeigen --seed 3      # eine Welt, der Plan und die wachsende Karte
python -m gitterwelt trainieren           # Erfahrung sammeln, Weltmodell trainieren (ca. 17 min GPU)
python -m gitterwelt auswerten --horizont 40
```

## Stufe 1: das Weltmodell

[weltmodell.py](weltmodell.py). Das Modell bekommt die Karte des Agenten, seine Position, den
gehaltenen Schlüssel und eine Handlung. Es sagt voraus, wie die Welt danach aussieht, wo der Agent
steht, was er hält, ob es eine Belohnung gibt und ob die Episode endet.

- **Im latenten Raum** (Idee von JEPA, Dreamer, MuZero): Die Karte wird einmal kodiert, ein Vektor
  pro Feld. Danach rechnet nur noch der Übergang von Zustand zu Zustand, ohne zwischendurch ein Bild
  zu erzeugen. Abgelesen wird nur zum Lernen und Messen.
- **Der Übergang** ist derselbe Baustein wie im Sudoku-Denkkern: zwei Attention- oder Mixer-Blöcke
  über die 121 Felder, für jeden Schritt dieselben Gewichte.
- **Training:** Vom Startzustand aus rechnet das Modell 8 Schritte im Kopf voraus und vergleicht jeden
  mit der echten Welt. Vorhergesagt werden nur Felder, die der Agent schon kennt. Was hinter der
  nächsten Ecke liegt, kann niemand wissen. Rauschfelder zählen nicht.
- **Erfahrung:** 20.000 Episoden, 962.000 Schritte. Davon verändern 32.000 die Welt (Kiste, Schlüssel,
  Tür), 11.400 enden am Ziel, 3.400 in einer Falle. Der Agent läuft zufällig, mit der Gewohnheit,
  meist in dieselbe Richtung weiterzulaufen. **Einschränkung:** 60 % der Episoden folgen
  zwischendurch Stücken aus dem Plan des Werkzeugs. Sonst kämen Schlüssel, Türen und Ziel kaum vor.
  Das Werkzeug sieht die ganze Welt. In Stufe 3 soll die Neugier diese Hilfe ersetzen.

**Ergebnis.** Drei Weltmodelle, je 10.000 Läufe, gemessen auf 4000 Ausschnitten aus 1000 neuen Welten.
Bis zu 40 Schritte im Kopf vorausgerechnet, mit den Handlungen, die der Agent dort tatsächlich
gemacht hat:

| Weltmodell | Parameter | Training | Position nach 1 / 10 / 20 / 40 | veränderte Felder nach 1 / 10 / 20 | ganze Karte nach 10 / 20 |
|---|---:|---:|---:|---:|---:|
| Attention, 8 Schritte | 418.000 | 17 min | 99,8 / 95,7 / 47,2 / 18,9 % | 85,9 / 95,9 / 81,5 % | 98,1 / 79,2 % |
| Attention, 16 Schritte | 418.000 | 28 min | 99,7 / 97,6 / 93,6 / 70,3 % | 86,3 / 96,9 / 92,4 % | 98,7 / 95,2 % |
| **Mixer, 8 Schritte** | 404.000 | **11 min** | **100 / 97,3 / 89,7 / 73,9 %** | **92,3 / 96,6 / 89,0 %** | 97,6 / 86,1 % |
| *nichts passiert* | | | 33,2 / 9,6 / 7,6 / 5,9 % | 0 / 0 / 0 % | 71,0 / 69,6 % |

"Training": Schritte, die das Training am Stück im Kopf vorausrechnet. "veränderte Felder": Felder,
die sich seit dem Start verändert haben (geschobene Kiste, aufgehobener Schlüssel, geöffnete Tür).
"ganze Karte": alle bekannten Felder richtig. "nichts passiert": die Vorhersage, dass alles bleibt,
wie es ist.

Ausführlich für Attention mit 8 Schritten:

| Schritte voraus | Position | Schlüssel | veränderte Felder | ganze Karte | Ziel/Falle erkannt | Fehlalarme |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99,8 % | 99,8 % | 85,9 % | 99,3 % | 100 % | 0 % |
| 2 | 99,7 % | 100 % | 92,4 % | 99,4 % | 100 % | 0 % |
| 5 | 98,9 % | 98,6 % | 95,1 % | 98,9 % | 49 % | 0,2 % |
| 10 | 95,7 % | 96,0 % | 95,9 % | 98,1 % | 56 % | 0,7 % |
| 20 | 47,2 % | 87,8 % | 81,5 % | 79,2 % | 5 % | 0,7 % |

- **Das Weltmodell kann im Kopf vorausrechnen.** Nach 10 Schritten stimmt die Position in 96–97 % der
  Fälle und die ganze bekannte Karte in 98 %. Ohne Modell ("nichts passiert") wären es 10 und 71 %.
- **Hier ist der Mixer besser, umgekehrt als beim Sudoku.** Er sagt weiter voraus (Position nach 20
  Schritten 90 statt 47 %), trifft den schweren ersten Schritt bei veränderten Feldern besser (92 statt
  86 %) und trainiert schneller. Vermutlich passt die Bauart zur Aufgabe: In der Gitterwelt wirkt
  alles nur auf die Nachbarfelder, immer gleich. Ein festes, gelerntes Mischen über die Positionen
  reicht dafür. Beim Sudoku muss jedes Feld je nach Inhalt auf andere achten, dort gewinnt Attention.
- **Länger üben hilft gegen das Wegdriften.** Mit 16 statt 8 Schritten im Training stimmt die
  Position bei Attention nach 20 Schritten in 94 statt 47 % der Fälle. Das kostet 65 % mehr
  Trainingszeit. Das Modell lernt also vor allem so weit vorauszurechnen, wie es geübt hat.
- **Am schwersten ist der erste Schritt bei veränderten Feldern.** Ob eine Kiste sich schieben lässt
  oder eine Tür aufgeht, hängt an Details. Danach steigt die Quote, weil frühere Änderungen einfach
  bestehen bleiben.
- **Ziel und Fallen sieht es 1–2 Schritte vorher sicher kommen**, weiter voraus nur in etwa der Hälfte
  der Fälle (alle drei Modelle). Dafür muss die Position genau im richtigen Schritt stimmen, und
  solche Ereignisse sind selten (gut 1 % der Schritte). Fehlalarme gibt es fast keine (unter 1 %).
- **Im latenten Raum bleiben ist besser als zwischendurch hinschauen.** Liest man nach jedem Schritt
  die Vorhersage ab und kodiert sie neu, stimmt die Position nach 10 Schritten nur noch in 58–73 %
  der Fälle statt 96–98 %. Der latente Zustand trägt mehr als die abgelesene Karte, zum Beispiel,
  was unter dem Agenten liegt.

Für Stufe 2 heißt das: Ein Planer kann etwa 10–20 Schritte im Kopf durchspielen, bevor er wieder
hinschauen muss. Das reicht für "erst den Schlüssel, dann die Tür", aber nicht für eine ganze Welt
in einem Zug.
