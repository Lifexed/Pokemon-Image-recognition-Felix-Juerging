"""
Robustheits-Störungen erzeugen (OpenCV) — reiner Bild-Generator.

Wendet Störungen (Licht, Rotation, Verdeckung, Rauschen, Unschärfe) auf den
Testdatensatz an und speichert sie nach testing/robustness/<bedingung>/.
Ausgewertet wird danach getrennt über den Java-BatchEvaluator (echter Stack):

    python testing/robustness_eval.py
    mvn compile exec:java "-Dexec.args=testing/robustness"

Benötigt: numpy, opencv-python
"""

from pathlib import Path
import sys
import numpy as np
import cv2

try:
    sys.stdout.reconfigure(encoding="utf-8")   # Windows-Konsole -> UTF-8
except Exception:
    pass

# Konfiguration
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
TEST_DIR   = ROOT / "testing/images-artwork"    # Quellbilder (bereinigt)
ROBUST_DIR = ROOT / "testing/robustness"        # Ausgabe

SEED = 42
_rng = np.random.default_rng(SEED)
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)          # BGR, uint8

def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(path))


# Störungen (BGR-uint8 -> BGR-uint8)
def s_none(img):   return img
def s_dark(img):   return cv2.convertScaleAbs(img, alpha=0.5, beta=0)     # Licht -50%
def s_bright(img): return cv2.convertScaleAbs(img, alpha=1.6, beta=0)     # Überbelichtung
def s_blur(img):   return cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)

def s_rotate(img, angle=30):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))   # weißer Rand

def s_occlude(img):
    # zentrales schwarzes Quadrat, ~35% der kürzeren Seite
    img = img.copy()
    h, w = img.shape[:2]
    side = int(min(h, w) * 0.35)
    x, y = (w - side) // 2, (h - side) // 2
    cv2.rectangle(img, (x, y), (x + side, y + side), (0, 0, 0), thickness=-1)
    return img

def s_noise(img):
    noisy = img.astype(np.float32) + _rng.normal(0, 25, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)

# (Ordnername, Anzeigename, Funktion); "original" = Baseline
PERTURBATIONS = [
    ("original", "Original (unverändert)", s_none),
    ("dark",     "Dunkel (Licht -50%)",    s_dark),
    ("bright",   "Hell (Licht +60%)",       s_bright),
    ("rotate30", "Rotation 30°",            s_rotate),
    ("occlude",  "Verdeckung 35%",          s_occlude),
    ("blur",     "Unschärfe (Gauß σ2)",     s_blur),
    ("noise",    "Rauschen (Gauß σ25)",     s_noise),
]


def main():
    if not TEST_DIR.is_dir():
        print(f"FEHLER: Quellordner nicht gefunden: {TEST_DIR}")
        return
    imgs = sorted(p for p in TEST_DIR.iterdir() if p.suffix.lower() in EXTS)
    if not imgs:
        print(f"FEHLER: keine Bilder in {TEST_DIR}")
        return

    print(f"{len(imgs)} Quellbilder aus {TEST_DIR.name}\n")
    for slug, label, fn in PERTURBATIONS:
        out = ROBUST_DIR / slug
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in imgs:
            img = imread_unicode(p)
            if img is None:
                continue
            imwrite_unicode(out / f"{p.stem}.png", fn(img))
            n += 1
        print(f"  {label:<26} -> testing/robustness/{slug}/  ({n} Bilder)")

    print("\nFertig. Auswertung im Java-Stack:")
    print('  mvn compile exec:java "-Dexec.args=testing/robustness"')


if __name__ == "__main__":
    main()
