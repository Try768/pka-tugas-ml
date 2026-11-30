"""
KNN klasifikasi - Drug Classification (prathamtripathi/drug-classification)

Cara pakai:
    pip install kagglehub scikit-learn pandas matplotlib tabulate
    python knn_drug.py                 # unduh dataset via kagglehub
    python knn_drug.py drug200.csv     # atau pakai CSV lokal
    python -i knn_drug.py              # lanjut tes prediksi di shell interaktif

Keluaran: output/hasil.md  (+ output/confusion_matrix.png)

Variabel global untuk tes hasil prediksi:
    MODEL, X_TEST, Y_TEST, Y_PRED, HASIL_PREDIKSI, AKURASI
    prediksi_baru(...)  -> prediksi untuk satu pasien baru
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------------------------------------- 1. Data
if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
    csv_path = sys.argv[1]
else:
    import kagglehub
    path = kagglehub.dataset_download("prathamtripathi/drug-classification")
    print("Path to dataset files:", path)
    csv_path = glob.glob(os.path.join(path, "*.csv"))[0]

df = pd.read_csv(csv_path)
FITUR = ["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]
TARGET = "Drug"
X, y = df[FITUR], df[TARGET]

# ----------------------------------------------------------- 2. Preprocessing
# BP & Cholesterol bersifat ordinal, Sex biner, Age & Na_to_K numerik (di-scale
# karena KNN berbasis jarak).
preprocess = ColumnTransformer([
    ("num", StandardScaler(), ["Age", "Na_to_K"]),
    ("sex", OrdinalEncoder(categories=[["F", "M"]]), ["Sex"]),
    ("bp", OrdinalEncoder(categories=[["LOW", "NORMAL", "HIGH"]]), ["BP"]),
    ("chol", OrdinalEncoder(categories=[["NORMAL", "HIGH"]]), ["Cholesterol"]),
])
pipe = Pipeline([("prep", preprocess), ("knn", KNeighborsClassifier())])

# ------------------------------------------------------------ 3. Train / test
X_train, X_TEST, y_train, Y_TEST = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# ------------------------------------------------ 4. Tuning k dengan CV (train)
param_grid = {
    "knn__n_neighbors": list(range(1, 26)),
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

# --------------------------------------------------------------- 5. Evaluasi
MODEL = grid.best_estimator_
Y_PRED = MODEL.predict(X_TEST)
AKURASI = accuracy_score(Y_TEST, Y_PRED)

HASIL_PREDIKSI = X_TEST.copy()
HASIL_PREDIKSI["Aktual"] = Y_TEST.values
HASIL_PREDIKSI["Prediksi"] = Y_PRED
HASIL_PREDIKSI["Benar"] = HASIL_PREDIKSI["Aktual"] == HASIL_PREDIKSI["Prediksi"]

labels = sorted(y.unique())
cm = confusion_matrix(Y_TEST, Y_PRED, labels=labels)
laporan = classification_report(Y_TEST, Y_PRED, labels=labels, zero_division=0)
salah = HASIL_PREDIKSI[~HASIL_PREDIKSI["Benar"]]

fig, ax = plt.subplots(figsize=(5.5, 4.5))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues",
                                                       colorbar=False)
ax.set_title("Confusion Matrix (data test)")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=130)
plt.close(fig)


def prediksi_baru(age, sex, bp, cholesterol, na_to_k):
    """Prediksi satu pasien baru. Contoh: prediksi_baru(40,'F','HIGH','NORMAL',20)"""
    baris = pd.DataFrame([{"Age": age, "Sex": sex, "BP": bp,
                           "Cholesterol": cholesterol, "Na_to_K": na_to_k}])
    return MODEL.predict(baris)[0]


# -------------------------------------------------------------- 6. Laporan md
bp = grid.best_params_
md = f"""# Hasil Klasifikasi KNN - Drug Classification

## Ringkasan
| Item | Nilai |
|---|---|
| Jumlah data | {len(df)} |
| Data latih / uji | {len(X_train)} / {len(X_TEST)} (80:20, stratified) |
| Fitur | {", ".join(FITUR)} |
| Target | {TARGET} ({", ".join(labels)}) |
| Parameter terbaik | k = {bp["knn__n_neighbors"]}, weights = {bp["knn__weights"]}, metric = {bp["knn__metric"]} |
| Akurasi CV 5-fold (data latih) | {grid.best_score_:.4f} |
| **Akurasi data uji** | **{AKURASI:.4f}** ({int(HASIL_PREDIKSI["Benar"].sum())}/{len(X_TEST)} benar) |

## Preprocessing
- `Age`, `Na_to_K`: StandardScaler (KNN sensitif terhadap skala jarak)
- `Sex`: F=0, M=1
- `BP`: LOW=0, NORMAL=1, HIGH=2 (ordinal)
- `Cholesterol`: NORMAL=0, HIGH=1 (ordinal)

## Classification Report
```
{laporan}
```

## Confusion Matrix
Baris = aktual, kolom = prediksi, urutan kelas: {", ".join(labels)}

{pd.DataFrame(cm, index=labels, columns=labels).to_markdown()}

![Confusion Matrix](confusion_matrix.png)

## Prediksi yang salah ({len(salah)})
{salah.to_markdown() if len(salah) else "Tidak ada, semua prediksi data uji benar."}

## Seluruh hasil prediksi data uji
{HASIL_PREDIKSI.to_markdown()}

## Tes prediksi lewat variabel global
```python
python -i knn_drug.py
>>> AKURASI
>>> HASIL_PREDIKSI.head()
>>> prediksi_baru(40, "F", "HIGH", "NORMAL", 20)
```
"""
with open(os.path.join(OUTPUT_DIR, "hasil.md"), "w", encoding="utf-8") as f:
    f.write(md)

print(f"Parameter terbaik : {bp}")
print(f"Akurasi data uji  : {AKURASI:.4f}")
print(f"Laporan disimpan  : {OUTPUT_DIR}/hasil.md")