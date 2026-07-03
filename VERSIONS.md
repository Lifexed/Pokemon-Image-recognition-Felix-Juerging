# Changelog

Alle Versionen folgen dem Schema `vMAJOR.MINOR`.

---

## v0.1 — Projektstruktur *(abgeschlossen)*

**Datum:** 2026-05-31

**Was wurde gemacht:**
- Maven-Projektstruktur mit Spring Boot + Vaadin + JavaCV (OpenCV)
- `Application.java` — Spring Boot Entry Point
- `RecognitionService.java` — OpenCV DNN Stub (lädt ONNX-Modell)
- `PokemonResult.java` — Ergebnis-Datenmodell
- `pom.xml` mit allen Abhängigkeiten
- `gen1_labels.txt` — 151 Pokémon-Namen
- `application.properties` — Basiskonfiguration
- `.gitignore`

**Bekannte Einschränkungen:**
- Kein trainiertes Modell vorhanden → Service gibt Platzhalter zurück
- Noch keine UI (kommt v0.5)

---

## v0.2 — Preprocessing Pipeline *(abgeschlossen)*

**Datum:** 2026-06-01

**Was wurde gemacht:**
- `ImagePreprocessor.java` — vollständige 4-Schritt-Pipeline:
  - Decode: Bild-Bytes → OpenCV Mat
  - Resize: auf 224×224 (MobileNetV2-Eingang, bicubic)
  - BGR→RGB: Kanalreihenfolge für ONNX-Modell korrekt
  - Normalize: [0,255] → [0.0,1.0] als float[] im CHW-Format
- `ImagePreprocessorTest.java` — 7 Unit-Tests (Resize, BGR→RGB, Normalisierung)

**Bekannte Einschränkungen:**
- Kein trainiertes Modell → Service gibt weiterhin Platzhalter zurück
- Noch keine UI (kommt v0.5)

---

## v0.3 — Python Training + ONNX Export *(abgeschlossen)*

**Datum:** 2026-06-01

**Was wurde gemacht:**
- `training/train.py`: MobileNetV2 Fine-Tuning auf 149 Gen-1-Klassen
  - Differenzielle Lernraten (Backbone 1e-5, Head 1e-4)
  - CosineAnnealingLR, Label Smoothing, starke Augmentierung
  - Vollständiger Backbone aufgetaut (kein Frozen-Feature-Extractor)
- `training/requirements.txt`: PyTorch CUDA, ONNX, scikit-learn
- `pokemon_classifier.onnx` exportiert (opset 17, validiert)
- `label_map.json`: Index → Pokémon-Name Mapping

**Ergebnis:**
- Klassen: 149 (Nidoran♀/♂ nicht im Datensatz)
- Val-Accuracy: **93%**

---

## v0.4 — Vollständige Modellerkennung *(abgeschlossen)*

**Datum:** 2026-06-01

**Was wurde gemacht:**
- `RecognitionService.java` komplett neu mit echter ONNX-Inferenz:
  - `label_map.json` laden: Modell-Index → Pokémon-Name
  - `gen1_labels.txt` laden: Pokémon-Name → Pokédex-Nummer
  - ONNX-Modell via OpenCV DNN laden
  - Inferenz-Pipeline: Decode → Resize → Blob → ImageNet-Normalisierung → DNN → Softmax → Top-5
- 149 Gen-1-Pokémon erkennbar (Nidoran♀/♂ nicht im Trainingsdatensatz)
- Softmax + Top-5 Logik aktiv

---

## v0.5 — Vaadin UI *(aktuell)*

**Datum:** 2026-06-01

**Was wurde gemacht:**
- `MainView.java`: Vollständige Single-Page UI
  - Datei-Upload (JPEG/PNG/BMP, max. 10 MB, Drag & Drop)
  - Bild-Vorschau direkt im Browser
  - Ergebniskarte: Pokémon-Name, Pokédex-Nummer, Konfidenz mit Farbindikator
  - Top-5 Alternativen mit Fortschrittsbalken
  - Modell-Status-Anzeige (geladen / Platzhalter-Modus)
  - Dunkles Design (Dark Mode)

---

## v0.6 — Top-5 & Pokédex-Infos *(geplant)*

- Top-5 Alternativen mit Balken-Darstellung
- Konfidenzwerte als Prozentanzeige
- Optionale Pokédex-Kurzbeschreibung

---

## Werkzeuge — Batch-Evaluierung *(abgeschlossen)*

**Datum:** 2026-06-16

**Was wurde gemacht:**
- `BatchEvaluator.java`: headless Test-Runner (ohne UI), nutzt denselben
  `RecognitionService` wie die Web-App
  - liest alle Bilder aus `testing/images/` (benannt nach Pokémon)
  - vergleicht Erkennung mit Soll-Wert aus dem Dateinamen
  - schreibt CSV-Bericht (Excel, 6 Ränge + Konfidenzen) + Zusammenfassung
    (Top-1/3/5-Genauigkeit, Fehlklassifikationen) nach `testing/reports/`
- `exec-maven-plugin` in `pom.xml` → Start via `mvn compile exec:java`
- `RecognitionService.getLabelNames()` für den Soll/Ist-Abgleich ergänzt
