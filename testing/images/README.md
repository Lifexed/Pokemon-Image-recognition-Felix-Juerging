# Testbilder

Lege hier die Bilder ab, die der Batch-Tester erkennen soll — idealerweise
ein Bild pro Pokémon (Gen 1).

## Namenskonvention

Der **Dateiname** bestimmt den Soll-Wert (welches Pokémon erwartet wird).
Es gibt zwei Möglichkeiten:

### Empfohlen: Pokédex-Nummer

Benenne die Datei einfach nach der Pokédex-Nummer — eindeutig und ohne
Schreibweisen-Fallen:

| Beispiel-Dateiname | erkannter Soll-Wert |
|--------------------|---------------------|
| `1.png`            | Bisasam (Bulbasaur) |
| `25.png`           | Pikachu             |
| `151.png`          | Mew                 |

### Alternativ: Pokémon-Name

| Beispiel-Dateiname     | erkannter Soll-Wert |
|------------------------|---------------------|
| `Pikachu.png`          | Pikachu             |
| `025_Pikachu.jpg`      | Pikachu             |
| `Charizard_2.jpg`      | Charizard           |
| `Mr-Mime.png`          | Mr-Mime             |

Erlaubte Formate: `.jpg`, `.jpeg`, `.png`, `.bmp`

Bei Namen ist der Vergleich tolerant: Groß-/Kleinschreibung, Bindestriche, eine
führende Pokédex-Nummer (`025_`) und ein Zähl-Suffix (`_2`) werden ignoriert.

## Hinweis zu Nidoran

Das Modell kennt **149** Klassen — `Nidoran-F` und `Nidoran-M` fehlten im
Trainingsdatensatz. Bilder dieser beiden werden im Bericht als
*„nicht im Modell"* markiert und fließen nicht in die Genauigkeit ein.

## Test starten

Aus dem Projekt-Hauptverzeichnis:

```bash
mvn compile exec:java
```

Eigener Bilderordner:

```bash
mvn compile exec:java -Dexec.args="C:/pfad/zu/bildern"
```

Die Ergebnisse landen in [`../reports/`](../reports/):
- `results_<zeit>.csv`  — vollständige Tabelle (öffnet direkt in Excel)
- `summary_<zeit>.txt`  — Genauigkeit + Fehlklassifikationen
