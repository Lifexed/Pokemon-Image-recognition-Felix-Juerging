# Pokémon Gen 1 Image Recognizer

Automatische Bilderkennung für alle 151 Pokémon der ersten Generation.  
Stack: **Java 17 · Spring Boot · Vaadin · OpenCV DNN · Python (Training)**

---

## Projektübersicht

Die Software nimmt ein Bild (Sprite, Screenshot, Anime-Frame) entgegen und gibt zurück, welches Gen-1-Pokémon darauf zu sehen ist — inklusive Konfidenzwert und Top-5-Alternativen.

Das Modell wird in Python trainiert (MobileNetV2 Fine-Tuning), als ONNX exportiert und in Java über das **OpenCV DNN-Modul** ausgeführt. Die Benutzeroberfläche ist eine Vaadin-Webanwendung.

---

## Versionsplan

| Version | Feature | Status |
|---------|---------|--------|
| v0.1 | Projektstruktur, Maven/Vaadin-Setup, OpenCV eingebunden | 🔄 In Arbeit |
| v0.2 | Preprocessing-Pipeline (Resize, Normalisierung via OpenCV) | ⏳ Geplant |
| v0.3 | Python-Training + ONNX-Export | ⏳ Geplant |
| v0.4 | Modell-Integration (OpenCV DNN, alle 151 Pokémon) | ⏳ Geplant |
| v0.5 | Vaadin-UI: Bild hochladen → Ergebnis anzeigen | ⏳ Geplant |
| v0.6 | Konfidenzwerte, Top-5-Anzeige, Pokédex-Infos | ⏳ Geplant |

---

## Architektur

```
Browser (Vaadin)
    │
    ▼
Spring Boot Backend
    │
    ├── RecognitionService
    │       └── OpenCV DNN → lädt pokemon_classifier.onnx
    │
    └── PokemonResult (Name, Dex-Nr., Konfidenz)

Training (Python, separat)
    └── MobileNetV2 Fine-Tuning → Export als .onnx
```

---

## Technologie-Stack

| Komponente | Technologie |
|---|---|
| Sprache | Java 17 |
| Build | Maven |
| Web-UI | Vaadin 24 |
| Backend | Spring Boot 3 |
| Bildverarbeitung | OpenCV (via JavaCV/Bytedeco) |
| ML-Inferenz | OpenCV DNN Module (ONNX) |
| Training | Python, PyTorch, MobileNetV2 |
| Versionierung | Git / GitHub |

---

## Datensatz

**Kaggle: [Pokémon Image Dataset](https://www.kaggle.com/datasets/lantian773030/pokemonclassification)**

- ~7.000 Bilder, 150 Klassen (Gen 1)
- Sprites, Artwork, Anime-Frames
- Download via Kaggle CLI: `kaggle datasets download lantian773030/pokemonclassification`

---

## Schnellstart

### Voraussetzungen
- Java 17+
- Maven 3.9+
- Python 3.10+ (nur für Training)

### Starten (ohne Modell)

```bash
mvn spring-boot:run
```

Die App startet auf `http://localhost:8080`.  
Ohne trainiertes Modell gibt der Service Platzhalter-Ergebnisse zurück.

### Training (Python)

```bash
cd training/
pip install -r requirements.txt
python train.py
# Ausgabe: models/pokemon_classifier.onnx
```

Die erzeugte `.onnx`-Datei nach `src/main/resources/models/` kopieren, dann App neu starten.

---

## Projektstruktur

```
pokemon-recognizer/
├── pom.xml
├── training/
│   ├── train.py                  # MobileNetV2 Fine-Tuning
│   └── requirements.txt
├── src/main/
│   ├── java/com/pokemonrecognizer/
│   │   ├── Application.java
│   │   ├── model/
│   │   │   └── PokemonResult.java
│   │   ├── service/
│   │   │   └── RecognitionService.java
│   │   └── ui/
│   │       └── MainView.java     (v0.5)
│   └── resources/
│       ├── models/               # pokemon_classifier.onnx (nach Training)
│       ├── labels/
│       │   └── gen1_labels.txt   # 151 Pokémon-Namen
│       └── application.properties
└── README.md
```

---

## Git-Workflow

Jede Version wird als eigener Commit mit Tag veröffentlicht:

```bash
git add .
git commit -m "feat: v0.1 – Projektstruktur und Maven/Vaadin-Setup"
git tag v0.1
git push origin main --tags
```
