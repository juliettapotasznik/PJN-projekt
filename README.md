# Analiza Poprawności Wykonywania Ćwiczeń Fitness

System **Computer Vision** do automatycznej klasyfikacji ćwiczeń fitness na podstawie danych z MediaPipe.

## 📁 Struktura Projektu

```
PJN-projekt/
│
├── src/                          # Kod źródłowy
│   ├── analyze/                  # Analiza i porównanie modeli
│   │   └── compare_lstm_models.py       # Porównanie 3 modeli (raw/bio/hybrid)
│   │
│   ├── lstm/                     # Trenowanie i analiza LSTM
│   │   ├── train_classifier.py          # Trenowanie modelu LSTM
│   │   ├── excercise_analyzer.py        # Główny analyzer
│   │   ├── analyze_form.py              # Analiza formy ćwiczenia
│   │   ├── extract_biomechanical_features.py  # Ekstrakcja cech bio
│   │   └── ollama_feedback.py           # Generator feedbacku (Ollama)
│   │
│   ├── nlp/                      # NLP - ocena feedbacku
│   │   └── evaluate_nlp_models.py       # Ewaluacja generatorów feedbacku
│   │
│   ├── preprocessing/            # Preprocessing wideo
│   │   ├── extract_pose_landmarks.py    # MediaPipe landmarks
│   │   ├── preprocess_videos.py         # Preprocessing wideo
│   │   ├── augment_videos.py            # Augmentacja danych
│   │   ├── filter_low_quality_videos.py # Filtrowanie niskiej jakości
│   │   └── remove_classes.py            # Usuwanie klas z datasetu
│   │
│   └── reference/                # Tworzenie referencji
│       └── create_reference_dataset.py  # Dataset referencyjny
│
├── data/                         # Datasety
│   ├── raw/                      # Surowe wideo
│   ├── processed/                # Przetworzone dane (landmarks)
│   └── references/               # Referencyjne datasety
│       └── exercise_references.pkl      # Dataset treningowy
│
├── models/                       # Wytrenowane modele
│   ├── best_improved_classifier_*.pth   # Modele LSTM (raw/bio/hybrid)
│   └── improved_label_encoder_*.pkl     # Label encodery
│
├── results/                      # Wyniki ewaluacji
│   ├── model_comparison.png             # Wykres porównawczy (9 metryk + radar)
│   ├── per_class_comparison.png         # Porównanie per-class F1
│   ├── improved_training_history.png    # Historia treningu
│   └── evaluation_results.json          # Wyniki NLP
│
├── requirements.txt              # Zależności Python
├── .gitignore                    # Pliki ignorowane przez git
└── README.md                     # Ten plik
```

## 🚀 Jak Uruchomić

### 1. Instalacja

```bash
# Sklonuj repozytorium
git clone https://github.com/juliettapotasznik/PJN-projekt
cd PJN-projekt

# Zainstaluj zależności
pip install -r requirements.txt
```

### 2. Trenowanie Modeli LSTM

```bash
# Trenuj model z cechami RAW (132 cechy - surowe koordynaty landmarks)
python src/lstm/train_classifier.py --feature-mode raw

# Trenuj model z cechami BIO (65 cech - kąty, odległości biomechaniczne)
python src/lstm/train_classifier.py --feature-mode bio

# Trenuj model HYBRID (197 cech - połączenie raw + bio)
python src/lstm/train_classifier.py --feature-mode hybrid
```

### 3. Porównanie Modeli

```bash
# Porównaj wszystkie 3 wytrenowane modele
python src/analyze/compare_lstm_models.py
```

**Output:**
- `results/model_comparison.png` - 9 wykresów porównawczych + radar chart
- `results/per_class_comparison.png` - per-class F1 + heatmap confusion matrix
- `results/model_comparison_report.txt` - szczegółowy raport tekstowy

### 4. Analiza Wideo w Czasie Rzeczywistym (Exercise Analyzer)

**Główne narzędzie do analizy wideo** - rozpoznaje ćwiczenie i opcjonalnie analizuje formę wykonania.

#### Klasyfikacja ćwiczenia z wideo:
```bash
# Podstawowa analiza - rozpoznaje ćwiczenie z wideo
python src/lstm/excercise_analyzer.py <ścieżka_do_wideo>
```

#### Pełna analiza z oceną formy:
```bash
# Analiza + sprawdzenie formy + feedback od AI
python src/lstm/excercise_analyzer.py <ścieżka_do_wideo> --analyze-form
```

**Przykłady:**
```bash
# Rozpoznaj ćwiczenie z pliku wideo
python src/lstm/excercise_analyzer.py data/videos/my_squat.mp4

# Pełna analiza: rozpoznanie + ocena formy + feedback Ollama
python src/lstm/excercise_analyzer.py data/videos/my_squat.mp4 --analyze-form
```

**Co robi analyzer:**

1. **Ekstrakcja Pose Landmarks** (MediaPipe):
   - Wykrywa 33 punkty kluczowe ciała w każdej klatce
   - Interpoluje brakujące landmarks
   - Sprawdza widoczność kluczowych części ciała (górna/dolna)

2. **Klasyfikacja LSTM (Hybrid Model)**:
   - Używa modelu hybrid (197 cech: 65 bio + 132 raw)
   - Rozpoznaje 1 z 6 ćwiczeń
   - Wyświetla Top-5 predykcji z prawdopodobieństwami

3. **Analiza Formy** (opcja `--analyze-form`):
   - Porównuje z referencyjnymi wzorcami
   - Analizuje kąty stawów (barki, łokcie, biodra, kolana)
   - Sprawdza pozycje ciała i symetrie L/R
   - Wystawia ocenę 0-100

4. **Feedback Ollama** (opcja `--analyze-form`):
   - Generuje naturalny feedback po polsku od "wirtualnego trenera"
   - Używa Ollama + llama3 do interpretacji analizy biomechanicznej
   - Podaje konkretne sugestie poprawy

**Output:**
- Raport w konsoli z:
  - Rozpoznanym ćwiczeniem + pewność
  - Top-5 predykcji
  - Oceną formy (0-100)
  - Listą problemów do poprawy
  - Szczegółami kątów, pozycji, symetrii
  - Feedbackiem od AI trenera
- Plik tekstowy: `form_analysis_<nazwa_wideo>_<ćwiczenie>.txt`

**Wymagania:**
- Wytrenowany model: `models/best_improved_classifier_hybrid.pth`
- Label encoder: `models/improved_label_encoder_hybrid.pkl`
- Plik referencyjny (dla `--analyze-form`): `data/references/exercise_references.pkl`
- Ollama (opcjonalnie, dla AI feedbacku): zainstalowana i uruchomiona lokalnie

## 📊 Klasyfikowane Ćwiczenia

System rozpoznaje **6 typów ćwiczeń fitness**:

1. **Squat** (Przysiad)
2. **Deadlift** (Martwy ciąg)
3. **Push-up** (Pompka)
4. **Pull-up** (Podciągnięcie)
5. **Lunge** (Wykrok)
6. **Bench Press** (Wyciskanie na ławce)

## 🔬 Tryby Cech (Feature Modes)

### RAW (132 cechy)
- Surowe koordynaty 3D (x, y, z) + visibility dla 33 landmarks MediaPipe
- Podstawowe informacje pozycji bez dodatkowej obróbki
- 33 landmarks × 4 wartości = 132 cechy

### BIO (65 cech)
- Cechy biomechaniczne wyekstrahowane z landmarks:
  - **Kąty stawów** (łokcie, kolana, biodra, ramiona)
  - **Odległości** między kluczowymi punktami
  - **Prędkości** ruchu (velocities)
- Więcej semantycznej informacji o ruchu

### HYBRID (197 cech)
- Połączenie RAW + BIO
- 132 cechy surowe + 65 cech biomechanicznych = 197 cech
- **Najlepsze wyniki** - łączy dokładność pozycji z semantyką ruchu

## 📊 Porównywane Metryki

Skrypt `compare_lstm_models.py` oblicza i porównuje:

- **Overall Accuracy** - dokładność ogólna
- **Macro F1** - średnia F1 ze wszystkich klas
- **Top-2 Accuracy** - czy prawdziwa klasa jest w top-2 predykcjach
- **Top-3 Accuracy** - czy prawdziwa klasa jest w top-3 predykcjach
- **Per-class Precision** - precyzja dla każdego ćwiczenia
- **Per-class Recall** - recall dla każdego ćwiczenia
- **Per-class F1** - F1-score dla każdego ćwiczenia
- **Confusion Matrix** - macierz pomyłek
- **Inference Time** - czas predykcji modelu

## 🎓 Architektura Modelu LSTM

```
[Wideo] → [MediaPipe] → [33 Landmarks × Klatki] → [Feature Extraction]
                                                          ↓
                                           [RAW: 132] [BIO: 65] [HYBRID: 197]
                                                          ↓
                                                   [LSTM Layers]
                                                   - Hidden: 384
                                                   - Layers: 2
                                                   - Dropout: 0.4
                                                          ↓
                                                [Dense Layer + Softmax]
                                                          ↓
                                           [Predykcja: 1 z 6 ćwiczeń]
```

### Szczegóły Architektury

- **Input**: Sekwencja landmarks (zmienna długość wideo)
- **LSTM**: 2 warstwy bidirectional LSTM (384 hidden units)
- **Regularization**: Dropout 0.4 + Weight Decay
- **Output**: Softmax over 6 klas ćwiczeń
- **Loss**: CrossEntropyLoss
- **Optimizer**: AdamW (lr=0.0005)

## 🔧 Technologie

- **Computer Vision**: MediaPipe (pose estimation)
- **Deep Learning**: PyTorch (LSTM)
- **Data Processing**: NumPy, Pandas, scikit-learn
- **Wizualizacja**: Matplotlib, Seaborn

## 📂 Wymagane Pliki

Przed uruchomieniem upewnij się, że masz:

1. **Dataset treningowy**: `data/references/exercise_references.pkl`
   - Zawiera landmarks MediaPipe dla wszystkich 6 ćwiczeń
   - Format: Lista par (features, labels)

2. **Po wytrenowaniu modeli** powstają pliki:
   - `best_improved_classifier_raw.pth` - wagi modelu RAW
   - `best_improved_classifier_bio.pth` - wagi modelu BIO
   - `best_improved_classifier_hybrid.pth` - wagi modelu HYBRID
   - `improved_label_encoder_*.pkl` - mapowanie nazw ćwiczeń na numery

## 📊 Przykładowe Wyniki

Po uruchomieniu `compare_lstm_models.py` otrzymasz:

### Tabela Porównawcza (w konsoli)
```
═══════════════════════════════════════════════════════════════════════
                    PORÓWNANIE MODELI LSTM
═══════════════════════════════════════════════════════════════════════

Feature Mode    Overall Acc    Macro F1    Top-2 Acc    Top-3 Acc
────────────────────────────────────────────────────────────────────────
Raw (132)          XX.XX%       0.XXXX      XX.XX%       XX.XX%
Bio (65)           XX.XX%       0.XXXX      XX.XX%       XX.XX%
Hybrid (197)       XX.XX%       0.XXXX      XX.XX%       XX.XX%
```

### Wykresy Wizualizacyjne

**`results/model_comparison.png`** zawiera:
1. Overall Accuracy (Bar chart)
2. Macro F1 Score (Bar chart)
3. Top-2/Top-3 Accuracy (Bar chart)
4. Per-class Precision (Bar chart)
5. Per-class Recall (Bar chart)
6. Per-class F1 (Bar chart)
7. Confusion Matrix dla RAW
8. Confusion Matrix dla BIO
9. Confusion Matrix dla HYBRID
10. **Radar Chart** - normalizowane metryki (łatwe porównanie)

**`results/per_class_comparison.png`** zawiera:
1. Per-class F1 comparison (grouped bar chart dla 6 ćwiczeń)
2. Confusion matrix heatmap (dla najlepszego modelu)

## 🙏 Podziękowania

- **MediaPipe** by Google - pose estimation
- **PyTorch** - deep learning framework
