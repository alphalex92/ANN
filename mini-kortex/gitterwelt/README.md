# Gitterwelt: Weltmodell und Wertsystem

Sudoku braucht weder ein Weltmodell noch ein Wertsystem: Es gibt keine Handlungen, keine Zeit und
keine Belohnung. Die Gitterwelt ist Schritt 3 der Reihenfolge in [ARCHITEKTUR.md](../ARCHITEKTUR.md).
Sie ist eine kleine, selbst entworfene Welt, in der ein Agent handeln, planen und erkunden muss. Sie
verwendet Bausteine aus `mini_kortex` (Mixer- und Attention-Block) und läuft auf derselben GPU in
Minuten.

Der Plan hat vier Stufen:

1. **Weltmodell:** Kann ein Netz die Folgen von Handlungen im Kopf vorausrechnen? Wie weit? *(fertig)*
2. **Planen:** Löst ein Agent Schlüssel-Tür-Aufgaben besser, wenn er vorher im Weltmodell probiert?
   Wie oft schiebt er ohne Planen eine Kiste fest? *(fertig)*
3. **Neugier:** Erkundet ein Agent ohne jede Belohnung sinnvoll? Fällt er auf das Rauschfeld herein? *(fertig)*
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
python -m gitterwelt trainieren --block mixer --laenge 16 --modell gitterwelt_weltmodell_mixer16.pt
python -m gitterwelt wert                 # Wert-Netz auf diesem Weltmodell (ca. 4 min)
python -m gitterwelt planen               # Agenten vergleichen (ca. 30 min)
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
| Mixer, 8 Schritte | 404.000 | 11 min | 100 / 97,3 / 89,7 / 73,9 % | 92,3 / 96,6 / 89,0 % | 97,6 / 86,1 % |
| **Mixer, 16 Schritte** | 404.000 | 17 min | **99,9 / 97,5 / 94,1 / 89,2 %** | 88,3 / 96,4 / 91,0 % | **98,5 / 95,6 %** |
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
  Position bei Attention nach 20 Schritten in 94 statt 47 % der Fälle, beim Mixer nach 40 Schritten
  in 89 statt 74 %. Das Modell lernt also vor allem so weit vorauszurechnen, wie es geübt hat. Der
  Mixer mit 16 Schritten ist das Weltmodell für Stufe 2.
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

## Stufe 2: Planen durch Probehandeln

Jetzt handelt ein Agent. Er sieht nur, was auf seiner Karte steht, und kennt die Welt nicht.

- **Wert-Netz** ([wert.py](wert.py)), der erste Teil des Wertsystems: Es liest den latenten Zustand
  und schätzt, wie viel Belohnung von dort noch zu erwarten ist (abgezinst mit 0,97 pro Schritt).
  Gelernt hat es aus der gesammelten Erfahrung, was nach jedem Zustand tatsächlich passiert ist. Es
  übt nicht nur auf eingelesenen Karten, sondern auch auf Zuständen, die das Weltmodell im Kopf
  vorausgerechnet hat. Genau dort braucht es der Planer: am Ende eines Gedankengangs.
- **Planer** ([planen.py](planen.py)): Er spielt 256 zufällige Handlungsfolgen gleichzeitig im
  Weltmodell durch, auf der GPU. Jede Folge wird bewertet:
  - erwartete Belohnung unterwegs, solange die Episode im Kopf noch läuft
  - plus der Wert am Ende
  - plus ein kleiner Bonus für jedes unbekannte Feld der Karte, das dabei in Sicht käme (0,01 pro Feld)

  Der Agent führt den ersten Schritt der besten Folge aus, schaut hin und plant neu. Den Rest der
  besten Folge nimmt er als Startpunkt für den nächsten Plan.
- **Metakognition**, hier eine einfache Regel: Tief geplant wird nur, wenn etwas Kritisches in Sicht
  ist (Kiste, Tür, Falle, Schlüssel, Ziel). Sonst reicht ein kurzer Plan mit 2 Schritten und 16 Folgen.
- **Werkzeug auf der Karte:** Hat der Agent das Ziel schon gesehen und findet der exakte Planer auf dem
  bekannten Teil der Karte einen sicheren Weg, folgt er ihm.
- **Werkzeug mit voller Sicht:** kennt die ganze Welt. Das ist die Obergrenze, kein fairer Agent.

300 neue Welten pro Agent, je bis 100 Schritte. "verbaut": Der Agent hat sich den Weg selbst
unmöglich gemacht, etwa eine Kiste in den Durchgang geschoben (laut Werkzeug, das Kisten als Wand
zählt). "Rechnen": Weltmodell-Schritte mal Folgen pro Handlung.

| Agent | Ziel | Falle | verbaut | Ø Schritte (bei Erfolg) | Rechnen |
|---|---:|---:|---:|---:|---:|
| Zufall | 0,7 % | 36,3 % | 0 % | 57 | 0 |
| Planer, 1 Schritt im Kopf | 9,3 % | 0 % | 0 % | 18 | 256 |
| Planer, 2 Schritte | 22,7 % | 0 % | 0 % | 26 | 512 |
| Planer, 4 Schritte | 67,7 % | 0 % | 0,7 % | 34 | 1.024 |
| **Planer, 8 Schritte** | **75,0 %** | 0 % | 0 % | 42 | 2.048 |
| Planer, 16 Schritte | 74,3 % | 0 % | 1,0 % | 45 | 4.096 |
| Planer 8, ohne Neugier-Bonus | 70,0 % | 0 % | 0 % | 41 | 2.048 |
| Planer 8 + Metakognition | 64,0 % | 0 % | 0,7 % | 42 | 1.525 |
| **Planer 8 + Werkzeug auf der Karte** | **76,0 %** | 0 % | 0,3 % | 40 | 1.898 |
| Planer 8 + Metakognition + Werkzeug | 71,0 % | 0 % | 0 % | 39 | 1.421 |
| *Werkzeug mit voller Sicht* | *100 %* | *0 %* | *0 %* | *22* | |

Mit 64 statt 256 Folgen pro Handlung erreichte der Planer mit 8 Schritten 71 % (erster Lauf).

- **Probehandeln wirkt.** Mit einem Schritt im Kopf erreicht der Agent das Ziel in 9 % der Welten,
  mit acht in 75 %. Der Zufall schafft unter 1 %. Ab 8 Schritten bringt mehr Tiefe nichts mehr:
  Bei zufälligen Folgen wird der Raum der Möglichkeiten zu groß, und das Weltmodell wird unsicherer.
- **In eine Falle läuft der Planer nie** (0 von 3000 Episoden), der Zufall in jeder dritten Welt.
  Das Weltmodell sagt die −1 sicher voraus, ein bis zwei Schritte reichen dafür.
- **Festschieben kommt fast nie vor** (unter 1 %). Kisten stehen allerdings selten im Weg, der
  Generator stellt sie nicht in Durchgänge.
- **Der Neugier-Bonus bringt 5 Punkte**, obwohl er so einfach ist.
- **Das Werkzeug hilft wenig** (+1 Punkt). Wenn der Agent das Ziel erst einmal gesehen hat, kommt er
  meist auch ohne Werkzeug hin.
- **Die Metakognition-Regel schadet** (−11 Punkte bei 25 % weniger Rechnen). Gerade in ruhigen
  Momenten, ohne etwas Kritisches in Sicht, muss der Agent weit vorausdenken, um zu entscheiden,
  wohin er erkunden soll. Eine bessere Metakognition müsste lernen, wann sich Nachdenken lohnt.

**Woran der Planer scheitert.** Eine genaue Zählung (150 Welten, Planer 8) ergab:
- In vier von fünf Misserfolgen hat der Agent das Ziel nie gesehen.
- In zwei von drei Misserfolgen hält er am Ende einen Schlüssel, der nirgends passt.

Er bleibt also beim Erkunden hängen, nicht beim Planen: Er weiß nicht, wo er suchen soll, und
merkt nicht, dass er erst den anderen Schlüssel holen muss. Das ist die Aufgabe von Stufe 3 (Neugier).
Und es zeigt eine Grenze des Wert-Netzes: Es hat die Rendite eines Agenten gelernt, der teils zufällig
und teils mit dem Plan des Werkzeugs lief, nicht die eines guten Erkunders.

Unterwegs gefunden: Das Werkzeug konnte anfangs keinen Schlüssel tauschen (aufheben mit vollem
Schlüsselbund). Es zählte dadurch 8–11 % der Episoden fälschlich als verbaut. Jetzt kennt es alle
Regeln für Schlüssel und Türen. Die Erfahrung für Weltmodell und Wert-Netz stammt noch aus der Zeit
davor. Das betrifft nur die Planer-Stücke beim Sammeln, nicht das Gelernte.

## Stufe 3: Neugier

Jetzt gibt es keine Belohnung mehr. Der Agent soll die Welt erkunden, weil er etwas Neues lernen will.

- **Ensemble** ([neugier.py](neugier.py)): fünf kleine Weltmodelle (Mixer, d = 64, 16 Schritte
  Rollout), jedes auf einer anderen Ziehung der Daten trainiert (Bootstrap). Sie sagen die nächste
  *Karte* voraus, also auch, was das Rauschfeld gleich zeigt.
- **Zwei Neugier-Signale** für jedes Feld in Sicht:
  - **Überraschung:** Wie unsicher ist die Vorhersage (mittlere Entropie)? Das ist naiv: Beim
    Rauschfeld bleibt sie immer hoch, egal wie viel der Agent schon gesehen hat.
  - **Uneinigkeit:** Wie sehr widersprechen sich die fünf Modelle (Entropie des Mittels minus
    mittlere Entropie)? Beim Rauschfeld sind sich alle einig, dass es 50:50 steht. Uneinig sind sie
    dort, wo es noch etwas zu lernen gibt.
- **Kartenbonus:** jedes unbekannte Feld, das in Sicht käme (wie in Stufe 2).
- Alle Erkunder planen wie in Stufe 2 (128 Folgen, 8 Schritte) und bekommen eine Strafe für die
  vorhergesagte Gefahr. Ohne sie lief der Kartenbonus-Erkunder in jeder vierten Welt in eine Falle:
  Ein Ende kostet ihn ja nur die Neugier, die danach noch käme.

**Die Signale im Test** (1-Schritt-Vorhersagen, Durchschnitt pro Feld in Sicht):

| Feld | Überraschung | Uneinigkeit |
|---|---:|---:|
| Rauschfeld | **0,77** | 0,040 |
| Feld, das sich gerade verändert (Kiste, Tür, Schlüssel) | 0,45 | **0,081** |
| alle übrigen Felder | 0,018 | 0,0014 |

### 3b: Erkunden ohne Belohnung

200 neue Welten, je 100 Schritte. "aufgedeckt": Anteil der Welt, der am Ende auf der Karte steht.
"Rauschen": Anteil der Schritte, in denen das Rauschfeld in Sicht ist.

| Erkunder | aufgedeckt | Ziel gesehen | Schlüssel | Tür auf | Kiste bewegt | Falle | Rauschen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zufall | 51,8 % | 15,5 % | 11,5 % | 1,5 % | 18,0 % | 31,0 % | 26,2 % |
| **Kartenbonus** | **72,4 %** | **42,5 %** | **13,5 %** | **11,5 %** | 2,0 % | 0 % | 24,2 % |
| Überraschung | 27,5 % | 7,5 % | 3,0 % | 0 % | 8,0 % | 0 % | 33,8 % |
| Uneinigkeit | 43,3 % | 16,0 % | 8,0 % | 0 % | 24,0 % | 0 % | 33,9 % |
| Kartenbonus + Überraschung | 45,6 % | 21,5 % | 7,0 % | 0 % | 9,0 % | 0 % | **73,2 %** |
| Kartenbonus + Uneinigkeit | 44,7 % | 14,5 % | 6,0 % | 0 % | 25,5 % | 0 % | 31,9 % |

- **Die Rauschfalle ist echt.** Mit Kartenbonus und Überraschung hat der Agent das Rauschfeld in drei
  von vier Schritten in Sicht: Er bleibt davor stehen und schaut zu. Mit Uneinigkeit statt
  Überraschung sind es 32 %, kaum mehr als ohne jedes Neugier-Signal (24 %).
- **Uneinigkeit führt zu dem, was sich lernen lässt:** Kisten. Die beiden Uneinigkeits-Erkunder
  bewegen in jeder vierten Welt eine Kiste, der Kartenbonus fast nie.
- **Am meisten deckt aber der einfache Kartenbonus auf**, und nur er öffnet Türen. Beide Signale aus
  dem Ensemble lenken in dieser kleinen Welt eher ab. Das Gewicht der Uneinigkeit (1,0 gegen 0,01 pro
  Feld) war nicht abgestimmt; ein kleineres könnte beides verbinden.
- **In Fallen läuft kein Erkunder**, dank der Gefahr-Strafe. Der Zufall in jeder dritten Welt.

### 3c: Lernen aus eigener Erfahrung

Jetzt ohne Werkzeug: Das Ensemble lernt nur aus dem, was der Agent selbst erlebt. Start mit 2000
Episoden Zufall, dann drei Runden mit je 1000 neuen Episoden. Neugierig heißt: Kartenbonus plus
Uneinigkeit. Zum Vergleich sammelt der Zufall die neuen Episoden. Danach wird gemessen, wie gut
Mitglied 0 auf den Testwelten vorhersagt, und ein Planer wie in Stufe 2 (mit neuem Wert-Netz auf
denselben Daten) spielt 300 Welten.

| | neugierig gesammelt | zufällig gesammelt |
|---|---:|---:|
| Schritte Erfahrung | 451.000 | 383.000 |
| davon Ereignisse (Kiste, Schlüssel, Tür) | 7.022 | 2.721 |
| Episoden mit Schlüssel (letzte Runde) | 59 % | 10 % |
| Episoden mit offener Tür (letzte Runde) | 21 % | 0,7 % |
| Fallen in den neuen Episoden | 4 | 1.047 |
| Position richtig nach 10 Schritten | 77 % | 73 % |
| Karte richtig nach 10 Schritten | 82 % | 81 % |
| Veränderte Felder richtig nach 10 Schritten | 50 % | 48 % |
| **Planer erreicht das Ziel** | **13 %** | **2 %** |

- **Neugier sammelt die interessantere Erfahrung**: zweieinhalbmal so viele Ereignisse, und von
  Runde zu Runde mehr. Der Erkunder hebt immer öfter Schlüssel auf (27 → 56 → 59 %) und öffnet Türen
  (0 → 7 → 21 %). Er lernt also, was er tun kann, und probiert es aus.
- **Das Weltmodell wird dadurch nur wenig besser** (2–4 Punkte). Bewegung und Wände lernt es auch aus
  Zufall.
- **Planen wird deutlich besser**: 13 % gegen 2 %. Der Wert-Netz-Planer lernt die Rendite nur aus
  Episoden, in denen das Ziel auch mal erreicht wurde, und davon gibt es in beiden Datensätzen wenige
  (33). Neugierige Daten zeigen aber den Weg dorthin: Schlüssel, Tür, neuer Raum.
- **Von Stufe 2 (75 %) ist das weit weg.** Dort war das Weltmodell doppelt so breit (d = 128) und
  lernte aus 20.000 Episoden, zu 60 % mit dem Plan des Werkzeugs, das das Ziel fast immer erreicht.
  Ohne Lehrer und ohne Belohnung beim Erkunden findet der Agent das Ziel zu selten, um daraus Planen
  zu lernen.

Was daraus folgt: Neugier und Ziel gehören zusammen. Ein Agent, der erkundet *und* das Ziel betritt,
sobald er es sieht, würde Daten sammeln, aus denen das Wert-Netz etwas lernen kann. Das ist ein
Kandidat für Stufe 4, zusammen mit dem Träumen.
