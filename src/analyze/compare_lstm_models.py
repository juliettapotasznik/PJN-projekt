"""
Porównanie modeli LSTM - Raw vs Bio vs Hybrid

Porównuje 3 wersje modelu:
- Raw (132): Surowe landmarks (33 × 4)
- Bio (65): Biomechaniczne cechy (kąty, odległości, velocities)
- Hybrid (197): Bio + Raw (65 + 132)

Metryki:
- Accuracy, Precision, Recall, F1-score
- Training time, Inference time
- Model size, Liczba parametrów
- Per-class performance
"""

import pickle
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import time
from lstm.train_classifier import ExerciseClassifier, load_dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from lstm.train_classifier import ExerciseDataset
from tqdm import tqdm
import pandas as pd


def load_model_and_evaluate(feature_mode='hybrid', dataset_file=r'data\references\exercise_references.pkl'):
    """
    Wczytuje wytrenowany model i oblicza wszystkie metryki ewaluacyjne

    Args:
        feature_mode: 'raw' (132), 'bio' (65), lub 'hybrid' (197)
        dataset_file: Ścieżka do pliku z danymi treningowymi

    Returns:
        Słownik z wynikami ewaluacji lub None jeśli model nie istnieje
    """

    # Ścieżki do plików modelu i encodera
    model_path = f'best_improved_classifier_{feature_mode}.pth'
    encoder_path = f'improved_label_encoder_{feature_mode}.pkl'

    # Sprawdzenie czy model istnieje
    if not Path(model_path).exists():
        print(f" Brak modelu {model_path}")
        return None

    print(f"Ewaluacja modelu: {feature_mode.upper()}")

    # 1. Wczytywanie label encoder (mapowanie nazw ćwiczeń na liczby 0-5)
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)

    # 2. Wczytywanie datasetu i konwersja etykiet tekstowych na numery
    print(f"Wczytywanie datasetu")
    features_list, labels_str = load_dataset(dataset_file, feature_mode=feature_mode)
    labels = label_encoder.transform(labels_str)

    # 3. Podział na train/val (80/20) z zachowaniem proporcji klas (stratify)
    # Używamy random_state=42 dla powtarzalności wyników
    X_train, X_val, y_train, y_val = train_test_split(
        features_list, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"Val set: {len(X_val)} próbek")

    # 4. Przygotowanie modelu
    input_size = features_list[0].shape[1]  # Liczba cech na klatkę (132/65/197)
    num_classes = len(label_encoder.classes_)  # 6 ćwiczeń
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Tworzenie architektury modelu ( identyczna jak podczas treningu)
    model = ExerciseClassifier(
        input_size=input_size,
        hidden_size=384,  # Rozmiar warstwy LSTM
        num_layers=2,     # 2 warstwy LSTM
        num_classes=num_classes,
        dropout=0.4       # Regularyzacja
    ).to(device)

    # Wczytywanie wytrenowanych wag
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # Tryb ewaluacji (wyłącza dropout)

    # 5. Obliczanie rozmiaru modelu i liczby parametrów
    model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)  # Rozmiar pliku w MB
    num_params = sum(p.numel() for p in model.parameters())  # Wszystkie parametry
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Trenowalne

    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Parameters: {num_params:,} (trainable: {num_trainable:,})")

    # 6. Pomiar czasu inference (szybkości predykcji)
    val_dataset = ExerciseDataset(X_val, y_val, max_frames=300, feature_mode=feature_mode)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Listy do zbierania wyników
    y_true = []        # Prawdziwe etykiety
    y_pred = []        # Przewidziane etykiety
    y_proba = []       # Prawdopodobieństwa dla każdej klasy
    inference_times = []  # Czasy predykcji

    print(f"Obliczanie predykcji.")

    # Wyłączenie gradientów (tylko ewaluujemy)
    with torch.no_grad():
        for landmarks, mask, labels in tqdm(val_loader, desc="Inference"):
            landmarks, mask, labels = landmarks.to(device), mask.to(device), labels.to(device)

            # Pomiar czasu inference dla tego batcha
            start_time = time.time()
            outputs = model(landmarks, mask)
            inference_time = time.time() - start_time

            # Czas na jeden przykład (batch_size próbek)
            inference_times.append(inference_time / landmarks.size(0))

            # Konwersja logitów na prawdopodobieństwa (softmax)
            probabilities = torch.softmax(outputs, dim=1)

            # Wybór klasy z najwyższym prawdopodobieństwem
            _, predicted = torch.max(outputs, 1)

            # Zbieranie wyników
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())
            y_proba.extend(probabilities.cpu().numpy())

    # Konwersja list na numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_proba = np.array(y_proba)

    # 7. Obliczanie metryk klasyfikacji

    # Dokładność ogólna (% poprawnych predykcji)
    overall_acc = accuracy_score(y_true, y_pred) * 100

    # Precision, Recall, F1 dla każdej klasy osobno
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(num_classes), average=None, zero_division=0
    )

    # Macro-averaged metryki (średnia arytmetyczna ze wszystkich klas)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )

    # Top-2 accuracy: czy prawdziwa klasa jest w top-2 przewidywaniach
    topk_pred = np.argsort(y_proba, axis=1)[:, -2:]  # 2 najwyższe klasy
    top2_correct = np.any(topk_pred == y_true[:, None], axis=1)
    top2_acc = np.mean(top2_correct) * 100

    # Średni czas inference w milisekundach
    avg_inference_time = np.mean(inference_times) * 1000

    # Pakowanie wyników do słownika
    results = {
        'feature_mode': feature_mode,
        'input_size': input_size,
        'num_params': num_params,
        'model_size_mb': model_size_mb,
        'overall_acc': overall_acc,
        'top2_acc': top2_acc,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'per_class_precision': precision,
        'per_class_recall': recall,
        'per_class_f1': f1,
        'support': support,
        'avg_inference_time_ms': avg_inference_time,
        'class_names': label_encoder.classes_
    }

    # Wyświetlenie podsumowania
    print(f"\n Wyniki:")
    print(f"   Accuracy:        {overall_acc:.2f}%")
    print(f"   Top-2 Accuracy:  {top2_acc:.2f}%")
    print(f"   Macro F1:        {macro_f1:.4f}")
    print(f"   Inference time:  {avg_inference_time:.3f} ms/sample")

    return results


def print_comparison_table(results_list):
    """
    Wyświetla tabelę porównawczą wszystkich 3 modeli
    """

    print("PORÓWNANIE MODELI - RAW vs BIO vs HYBRID")

    # Nagłówek tabeli z nazwami kolumn
    print(f"\n{'Model':<10} {'Input':>7} {'Params':>12} {'Size':>10} {'Acc':>8} {'Top-2':>8} "
          f"{'Prec':>8} {'Rec':>8} {'F1':>8} {'Time':>10}")
    print("-"*100)

    # Wyświetlenie wiersza dla każdego modelu
    for result in results_list:
        mode = result['feature_mode'].upper()
        input_size = result['input_size']
        params = result['num_params']
        size = result['model_size_mb']
        acc = result['overall_acc']
        top2 = result['top2_acc']
        prec = result['macro_precision']
        rec = result['macro_recall']
        f1 = result['macro_f1']
        time_ms = result['avg_inference_time_ms']

        print(f"{mode:<10} {input_size:>7} {params:>12,} {size:>9.2f}MB {acc:>7.2f}% {top2:>7.2f}% "
              f"{prec:>8.4f} {rec:>8.4f} {f1:>8.4f} {time_ms:>8.3f}ms")

    print("-"*100)

    # Znalezienie najlepszego modelu dla każdej metryki
    best_acc_idx = np.argmax([r['overall_acc'] for r in results_list])  # Najwyższa dokładność
    best_f1_idx = np.argmax([r['macro_f1'] for r in results_list])  # Najwyższy F1
    best_speed_idx = np.argmin([r['avg_inference_time_ms'] for r in results_list])  # Najszybszy
    smallest_idx = np.argmin([r['model_size_mb'] for r in results_list])  # Najmniejszy

    print(f"\n NAJLEPSZE MODELE:")
    print(f"   Najwyższa dokładność:  {results_list[best_acc_idx]['feature_mode'].upper()} "
          f"({results_list[best_acc_idx]['overall_acc']:.2f}%)")
    print(f"   Najwyższy Macro F1:    {results_list[best_f1_idx]['feature_mode'].upper()} "
          f"({results_list[best_f1_idx]['macro_f1']:.4f})")
    print(f"   Najszybszy Inference:  {results_list[best_speed_idx]['feature_mode'].upper()} "
          f"({results_list[best_speed_idx]['avg_inference_time_ms']:.3f}ms)")
    print(f"   Najmniejszy rozmiar:   {results_list[smallest_idx]['feature_mode'].upper()} "
          f"({results_list[smallest_idx]['model_size_mb']:.2f}MB)")


def plot_comparison_charts(results_list, save_path='results/model_comparison.png'):
    """
    Tworzy 9 wykresów porównawczych modeli (+ radar chart)

    """

    print(f"\n Tworzenie wykresów porównawczych...")

    # Tworzenie figury z siatką 3x3 (9 wykresów)
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # Przygotowanie danych do wizualizacji
    modes = [r['feature_mode'].upper() for r in results_list]  # ['RAW', 'BIO', 'HYBRID']
    colors = ['#3498db', '#e74c3c', '#2ecc71']  # Niebieski, Czerwony, Zielony

    # 1. Wykres dokładności ogólnej
    ax1 = fig.add_subplot(gs[0, 0])
    accs = [r['overall_acc'] for r in results_list]
    bars = ax1.bar(modes, accs, color=colors, alpha=0.7)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Overall Accuracy', fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 100])
    ax1.grid(axis='y', alpha=0.3)
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 2. Macro F1-score
    ax2 = fig.add_subplot(gs[0, 1])
    f1s = [r['macro_f1'] for r in results_list]
    bars = ax2.bar(modes, f1s, color=colors, alpha=0.7)
    ax2.set_ylabel('Macro F1-score', fontsize=11)
    ax2.set_title('Macro F1-score', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 1.0])
    ax2.grid(axis='y', alpha=0.3)
    for bar, f1 in zip(bars, f1s):
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{f1:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 3. Top-2 Accuracy
    ax3 = fig.add_subplot(gs[0, 2])
    top2s = [r['top2_acc'] for r in results_list]
    bars = ax3.bar(modes, top2s, color=colors, alpha=0.7)
    ax3.set_ylabel('Top-2 Accuracy (%)', fontsize=11)
    ax3.set_title('Top-2 Accuracy', fontsize=13, fontweight='bold')
    ax3.set_ylim([0, 100])
    ax3.grid(axis='y', alpha=0.3)
    for bar, top2 in zip(bars, top2s):
        ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{top2:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 4. Precision, Recall, F1 (grouped bar)
    ax4 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(modes))
    width = 0.25
    precs = [r['macro_precision'] for r in results_list]
    recs = [r['macro_recall'] for r in results_list]
    f1s_grouped = [r['macro_f1'] for r in results_list]
    ax4.bar(x - width, precs, width, label='Precision', color='#3498db', alpha=0.7)
    ax4.bar(x, recs, width, label='Recall', color='#e74c3c', alpha=0.7)
    ax4.bar(x + width, f1s_grouped, width, label='F1-score', color='#2ecc71', alpha=0.7)
    ax4.set_ylabel('Score', fontsize=11)
    ax4.set_title('Precision, Recall, F1 (Macro)', fontsize=13, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(modes)
    ax4.legend()
    ax4.set_ylim([0, 1.0])
    ax4.grid(axis='y', alpha=0.3)

    # 5. Inference Time
    ax5 = fig.add_subplot(gs[1, 1])
    times = [r['avg_inference_time_ms'] for r in results_list]
    bars = ax5.bar(modes, times, color=colors, alpha=0.7)
    ax5.set_ylabel('Time (ms/sample)', fontsize=11)
    ax5.set_title('Inference Time', fontsize=13, fontweight='bold')
    ax5.grid(axis='y', alpha=0.3)
    for bar, t in zip(bars, times):
        ax5.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{t:.3f}ms', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 6. Model Size
    ax6 = fig.add_subplot(gs[1, 2])
    sizes = [r['model_size_mb'] for r in results_list]
    bars = ax6.bar(modes, sizes, color=colors, alpha=0.7)
    ax6.set_ylabel('Size (MB)', fontsize=11)
    ax6.set_title('Model Size', fontsize=13, fontweight='bold')
    ax6.grid(axis='y', alpha=0.3)
    for bar, size in zip(bars, sizes):
        ax6.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{size:.2f}MB', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 7. ilosc parametrow
    ax7 = fig.add_subplot(gs[2, 0])
    params = [r['num_params'] for r in results_list]
    bars = ax7.bar(modes, params, color=colors, alpha=0.7)
    ax7.set_ylabel('Parameters', fontsize=11)
    ax7.set_title('Number of Parameters', fontsize=13, fontweight='bold')
    ax7.grid(axis='y', alpha=0.3)
    for bar, p in zip(bars, params):
        ax7.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{p:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 8. Input Size
    ax8 = fig.add_subplot(gs[2, 1])
    input_sizes = [r['input_size'] for r in results_list]
    bars = ax8.bar(modes, input_sizes, color=colors, alpha=0.7)
    ax8.set_ylabel('Input Dimension', fontsize=11)
    ax8.set_title('Input Size (features per frame)', fontsize=13, fontweight='bold')
    ax8.grid(axis='y', alpha=0.3)
    for bar, inp in zip(bars, input_sizes):
        ax8.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{inp}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 9. Wykres radarowy (porównanie ogólne znormalizowane)
    ax9 = fig.add_subplot(gs[2, 2], projection='polar')

    # Kategorie do porównania na wykresie radarowym
    categories = ['Accuracy', 'Top-2 Acc', 'F1-score', 'Speed', 'Size']
    N = len(categories)

    # Normalizacja metryk do zakresu [0, 1] (wyżej = lepiej dla wszystkich)
    norm_accs = [r['overall_acc'] / 100 for r in results_list]  # Accuracy 0-100% → 0-1
    norm_top2s = [r['top2_acc'] / 100 for r in results_list]    # Top-2 Acc 0-100% → 0-1
    norm_f1s = [r['macro_f1'] for r in results_list]            # F1 już jest 0-1

    # Dla czasu i rozmiaru: niższa wartość = lepiej, więc odwracamy (1 - normalized)
    max_time = max(times)
    norm_speeds = [1 - (t / max_time) for t in times]  # Szybszy czas = wyższy wynik
    max_size = max(sizes)
    norm_sizes = [1 - (s / max_size) for s in sizes]   # Mniejszy rozmiar = wyższy wynik

    # Przygotowanie kątów dla wykresu radarowego (5 kategorii)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Domknięcie okręgu

    # Rysowanie linii dla każdego modelu
    for i, result in enumerate(results_list):
        # Wartości dla 5 kategorii
        values = [norm_accs[i], norm_top2s[i], norm_f1s[i], norm_speeds[i], norm_sizes[i]]
        values += values[:1]  # Domknięcie okręgu

        # Linia + wypełnienie
        ax9.plot(angles, values, 'o-', linewidth=2, label=modes[i], color=colors[i])
        ax9.fill(angles, values, alpha=0.15, color=colors[i])

    # Ustawienia wykresu
    ax9.set_xticks(angles[:-1])
    ax9.set_xticklabels(categories, fontsize=10)
    ax9.set_ylim(0, 1)  # Wszystkie metryki znormalizowane 0-1
    ax9.set_title('Porównanie ogólne (znormalizowane)', fontsize=13, fontweight='bold', pad=20)
    ax9.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax9.grid(True)

    # Tytuł całej figury
    plt.suptitle('Porównanie modeli LSTM: RAW vs BIO vs HYBRID', fontsize=16, fontweight='bold', y=0.995)

    # Zapisanie wykresu do pliku
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   Zapisano: {save_path}")

    plt.close()


def plot_per_class_comparison(results_list, save_path='results/per_class_comparison.png'):
    """
    Tworzy porównanie F1-score dla każdej klasy (ćwiczenia)

    """

    print(f"\n Tworzenie wykresów porównania per-class...")

    # Pobranie nazw klas 
    class_names = results_list[0]['class_names']  # 6 ćwiczeń
    num_classes = len(class_names)

    # Tworzenie figury z 2 wykresami (jeden nad drugim)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

    # Przygotowanie danych do wizualizacji
    x = np.arange(num_classes)  # Pozycje na osi X (0, 1, 2, 3, 4, 5)
    width = 0.25  # Szerokość słupka
    colors = ['#3498db', '#e74c3c', '#2ecc71']  # Kolory dla 3 modeli

    # 1. Wykres słupkowy - porównanie F1-score dla każdej klasy
    for i, result in enumerate(results_list):
        # Przesunięcie słupków dla każdego modelu (-width, 0, +width)
        offset = (i - 1) * width
        mode = result['feature_mode'].upper()
        f1s = result['per_class_f1']  # F1 dla każdej z 6 klas
        ax1.bar(x + offset, f1s, width, label=mode, color=colors[i], alpha=0.7)

    # Ustawienia wykresu słupkowego
    ax1.set_xlabel('Klasa (ćwiczenie)', fontsize=12)
    ax1.set_ylabel('F1-score', fontsize=12)
    ax1.set_title('Porównanie F1-score dla każdej klasy', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim([0, 1.05])

    # 2. Heatmapa - macierz F1-scores (modele x klasy)
    f1_matrix = np.array([r['per_class_f1'] for r in results_list])  # Macierz 3x6
    modes = [r['feature_mode'].upper() for r in results_list]

    # Tworzenie heatmapy z adnotacjami (wartości wyświetlone w komórkach)
    sns.heatmap(f1_matrix, annot=True, fmt='.3f', cmap='RdYlGn', ax=ax2,
                xticklabels=class_names, yticklabels=modes,
                cbar_kws={'label': 'F1-score'}, vmin=0, vmax=1)
    ax2.set_title('Heatmapa F1-score (modele × klasy)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Klasa (ćwiczenie)', fontsize=12)
    ax2.set_ylabel('Model', fontsize=12)
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()

    # Zapisanie wykresu do pliku
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"   Zapisano: {save_path}")

    plt.close()

def main():
    """
    Główna funkcja - porównuje 3 wytrenowane modele LSTM

    Proces:
    1. Parsowanie argumentów (ścieżka do datasetu)
    2. Ewaluacja każdego z 3 modeli (raw, bio, hybrid)
    3. Wyświetlenie tabeli porównawczej
    4. Generowanie wykresów porównawczych

    Output:
    - results/model_comparison.png (9 wykresów + radar chart)
    - results/per_class_comparison.png (per-class F1 + heatmap)
    """

    # Ścieżka do datasetu 
    dataset_file = r'data\references\exercise_references.pkl'

    print("PORÓWNANIE MODELI LSTM: RAW vs BIO vs HYBRID")

    # Ewaluacja wszystkich 3 modeli
    results_list = []

    for feature_mode in ['raw', 'bio', 'hybrid']:
        # Wczytanie i ewaluacja modelu dla danego trybu cech
        result = load_model_and_evaluate(feature_mode=feature_mode, dataset_file=dataset_file)
        if result is not None:
            results_list.append(result)

    # Sprawdzenie czy znaleziono jakiekolwiek modele
    if len(results_list) == 0:
        print("\n Brak wytrenowanych modeli!")
        return

    # Wyświetlenie tabeli porównawczej w konsoli
    print_comparison_table(results_list)

    # Generowanie wykresów wizualizacyjnych
    plot_comparison_charts(results_list)  # 9 wykresów + radar chart
    plot_per_class_comparison(results_list)  # Per-class F1 + heatmap


    print("PORÓWNANIE ZAKOŃCZONE")
    print(f"\nWyniki zapisane w folderze: results/")
    print(f"  - model_comparison.png (9 wykresów + radar chart)")
    print(f"  - per_class_comparison.png (per-class F1 + heatmap)")



if __name__ == '__main__':
    main()
