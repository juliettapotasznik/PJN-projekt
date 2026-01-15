"""
Analiza wideo z użyciem LSTM Model
Używa trybu hybrid: 197 cech (65 bio + 132 raw)
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import torch
import torch.nn as nn
from pathlib import Path
from collections import deque
from extract_biomechanical_features import extract_biomechanical_features_sequence
from train_classifier import ExerciseClassifier
from analyze_form import compare_with_reference, format_analysis_report


def interpolate_landmarks(landmarks_array):
    """
    Wypełnia brakujące landmarks (NaN) 
    
    """
    num_frames, num_landmarks, num_coords = landmarks_array.shape
    result = landmarks_array.copy()

    for landmark_idx in range(num_landmarks):
        for coord_idx in range(num_coords):
            values = result[:, landmark_idx, coord_idx]

            # znajdywanie ideksow klatek ktore nie sa nan
            valid_mask = ~np.isnan(values) # negacja
            valid_indices = np.where(valid_mask)[0]

            if len(valid_indices) == 0:
                # Wszystkie wartości NaN - wypełnismy zerami
                result[:, landmark_idx, coord_idx] = 0.0
                continue

            if len(valid_indices) == num_frames:
                continue

          
            invalid_indices = np.where(~valid_mask)[0]

            for invalid_idx in invalid_indices:
                # znajdywanie najbliższe dobre wartości z obu stron
                left_valid = valid_indices[valid_indices < invalid_idx]
                right_valid = valid_indices[valid_indices > invalid_idx]

                if len(left_valid) > 0 and len(right_valid) > 0:
                    # Interpolacja liniowa 
                    left_idx = left_valid[-1]
                    right_idx = right_valid[0]

                    left_val = values[left_idx]
                    right_val = values[right_idx]

                    # obliczanie wartosci posredniej 
                    t = (invalid_idx - left_idx) / (right_idx - left_idx)
                    result[invalid_idx, landmark_idx, coord_idx] = left_val + t * (right_val - left_val)

                
    return result


def load_lstm_model():
    """Wczytuje LSTM model i label encoder"""

    # Ścieżki względem katalogu głównego projektu
    project_root = Path(__file__).parent.parent.parent
    model_path = project_root / 'models' / 'best_improved_classifier_hybrid.pth'
    encoder_path = project_root / 'models' / 'improved_label_encoder_hybrid.pkl'

    print(f"Wczytywanie modelu LSTM ")

    # wczytywanie label encoder
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)

    # budowanie modelu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # wczytywanie checkpoint aby sprawdzić architekturę
    checkpoint = torch.load(model_path, map_location=device)

    # wykrywanie input_size z pierwszej warstwy
    first_layer_weight = checkpoint['feature_extractor.0.weight']
    input_size = first_layer_weight.shape[1]

    # wykrywanie hidden_size z LSTM
    lstm_weight = checkpoint['lstm.weight_hh_l0']
    hidden_size = lstm_weight.shape[1]

    print(f"  Wykryto architekturę z checkpointa:")
    print(f"    Input size: {input_size}")
    print(f"    Hidden size: {hidden_size}")

    model = ExerciseClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        num_classes=len(label_encoder.classes_),
        dropout=0.4
    ).to(device)

    # wczytywanie wagi
    model.load_state_dict(checkpoint)
    model.eval()

    print(f"Model zaladowany")
    print(f"  Input size: {input_size}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Device: {device}")
    print(f"  Liczba klas: {len(label_encoder.classes_)}")
    
    return model, label_encoder, device, input_size


def check_landmark_visibility(landmarks, visibility_threshold=0.5):
    """
    Sprawdza czy kluczowe części ciała są widoczne w wideo

    """
    # Kluczowe indeksy landmarks
    LOWER_BODY_INDICES = [23, 24, 25, 26, 27, 28]  # biodra, kolana, kostki
    UPPER_BODY_INDICES = [11, 12, 13, 14, 15, 16]  # ramiona, łokcie, nadgarstki

    # obliczanie średnią visibility dla każdego landmarka
    avg_visibility = {}
    landmark_names = {
        23: 'Left Hip', 24: 'Right Hip',
        25: 'Left Knee', 26: 'Right Knee',
        27: 'Left Ankle', 28: 'Right Ankle',
        11: 'Left Shoulder', 12: 'Right Shoulder',
        13: 'Left Elbow', 14: 'Right Elbow',
        15: 'Left Wrist', 16: 'Right Wrist'
    }

    for idx in LOWER_BODY_INDICES + UPPER_BODY_INDICES:
        avg_vis = np.mean([frame[idx, 3] for frame in landmarks])
        avg_visibility[idx] = avg_vis

    # sprawdzanie widoczność
    lower_body_visible = all(avg_visibility[idx] > visibility_threshold for idx in LOWER_BODY_INDICES)
    upper_body_visible = all(avg_visibility[idx] > visibility_threshold for idx in UPPER_BODY_INDICES)

    # znajdywanie brakującej części
    missing_parts = []
    for idx, name in landmark_names.items():
        if avg_visibility[idx] < visibility_threshold:
            missing_parts.append(f"{name} ({avg_visibility[idx]:.2f})")

    return {
        'full_body_visible': lower_body_visible and upper_body_visible,
        'lower_body_visible': lower_body_visible,
        'upper_body_visible': upper_body_visible,
        'missing_parts': missing_parts,
        'avg_visibility': avg_visibility
    }


def extract_landmarks_from_video(video_path, max_frames=300):
    """Ekstraktuje landmarks z wideo używając MediaPipe"""

    print(f"\n[1/2] Ekstrakcja landmarks z wideo...")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.3,  
        min_tracking_confidence=0.3,
        smooth_landmarks=True  # Wygładzanie między klatkami
    )

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Nie można otworzyć wideo: {video_path}")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"  Liczba klatek: {total_frames}")
    print(f"  FPS: {fps:.1f}")
    print(f"  Max frames: {max_frames}")

    landmarks_sequence = []
    frame_count = 0

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # MediaPipe wymaga RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(frame_rgb)

        if results.pose_landmarks:
            # Ekstraktuje landmarks (33 punkty × 4 współrzędne)
            landmarks_frame = []
            for landmark in results.pose_landmarks.landmark:
                landmarks_frame.append([
                    landmark.x,
                    landmark.y,
                    landmark.z,
                    landmark.visibility
                ])

            landmarks_sequence.append(landmarks_frame)
        else:
            # Dodaje NaN frame jeśli nie wykryto
            landmarks_sequence.append([[np.nan] * 4 for _ in range(33)])

        if frame_count % 30 == 0:
            print(f"  Przetworzono {frame_count}/{min(total_frames, max_frames)} klatek")

    cap.release()
    pose.close()

    if len(landmarks_sequence) == 0:
        print(f"Nie znaleziono żadnych landmarks!")
        return None

    landmarks_array = np.array(landmarks_sequence, dtype=np.float32)

    # Interpoluje brakujące klatki (tak jak w treningu)
    if np.isnan(landmarks_array).any():
        print(f"  Wykryto brakujące landmarks - interpolacja...")
        nan_frames_before = np.sum(np.isnan(landmarks_array).any(axis=(1, 2)))
        landmarks_array = interpolate_landmarks(landmarks_array)
        nan_frames_after = np.sum(np.isnan(landmarks_array).any(axis=(1, 2)))
        print(f"  Przed interpolacją: {nan_frames_before} klatek z NaN")
        print(f"  Po interpolacji: {nan_frames_after} klatek z NaN")

    print(f"Wyekstrahowano {len(landmarks_sequence)} klatek z landmarks")
    print(f"  Shape: {landmarks_array.shape}")

    return landmarks_array


def classify_exercise_lstm(landmarks, model, label_encoder, device, max_frames=300, model_input_size=None):
    """Klasyfikuje ćwiczenie używając LSTM"""

    print(f"\n[2/2] Klasyfikacja ćwiczenia (LSTM hybrid)...")

    # Ekstraktuj per-frame features (hybrid mode)
    # Bio (65) + Raw (132) = 197
    bio_features = extract_biomechanical_features_sequence(landmarks)  # (T, 65)
    raw_features = landmarks.reshape(landmarks.shape[0], -1)  # (T, 132)
    features = np.concatenate([bio_features, raw_features], axis=1)  # (T, 197)

    # Jeśli model oczekuje innej liczby cech (stary format), dostosuj
    if model_input_size is not None and features.shape[1] != model_input_size:
        print(f"  UWAGA: Model oczekuje {model_input_size} cech, dostosowywanie z {features.shape[1]}...")
        if model_input_size < features.shape[1]:
            # obcinanie nadmiarowe cechy
            features = features[:, :model_input_size]
        else:
            # dodanie padding zerami
            padding = np.zeros((features.shape[0], model_input_size - features.shape[1]), dtype=np.float32)
            features = np.concatenate([features, padding], axis=1)

    print(f"  Wyekstrahowano features: {features.shape}")

    # Padding/truncate do max_frames
    num_frames = features.shape[0]
    feature_dim = features.shape[1]

    if num_frames > max_frames:
        features = features[:max_frames]
        num_frames = max_frames
    elif num_frames < max_frames:
        padding = np.zeros((max_frames - num_frames, feature_dim), dtype=np.float32)
        features = np.concatenate([features, padding], axis=0)

    # Maska dla paddingu
    mask = np.ones(max_frames, dtype=np.float32)
    if num_frames < max_frames:
        mask[num_frames:] = 0

    # Konwersja do tensora
    features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)  # (1, T, F)
    mask_tensor = torch.FloatTensor(mask).unsqueeze(0).to(device)  # (1, T)

    # Predykcja
    with torch.no_grad():
        outputs = model(features_tensor, mask_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()

    # Klasa z największym prawdopodobieństwem
    predicted_class_idx = np.argmax(probabilities)
    predicted_class = label_encoder.inverse_transform([predicted_class_idx])[0]

    # Top 5 predykcje
    top5_indices = np.argsort(probabilities)[::-1][:5]

    print(f"\nRozpoznane cwiczenie: {predicted_class}")
    print(f"  Pewnosc: {probabilities[predicted_class_idx]*100:.2f}%")

    print(f"\n  Top 5 predykcje:")
    for i, idx in enumerate(top5_indices, 1):
        class_name = label_encoder.inverse_transform([idx])[0]
        prob = probabilities[idx]
        print(f"    {i}. {class_name:30s}: {prob*100:.2f}%")

    return {
        'predicted_class': predicted_class,
        'confidence': float(probabilities[predicted_class_idx]),
        'probabilities': {
            label_encoder.inverse_transform([i])[0]: float(probabilities[i])
            for i in range(len(probabilities))
        },
        'num_frames': num_frames
    }


def analyze_video_lstm(video_path, max_frames=300):
    """Główna funkcja analizująca wideo"""

    print(f"ANALIZA WIDEO - LSTM HYBRID MODEL")

    if not Path(video_path).exists():
        print(f"Plik nie istnieje: {video_path}")
        return

    print(f"\nPlik wideo: {video_path}")

    # 1. Wczytuje model
    result = load_lstm_model()
    if result[0] is None:
        return
    model, label_encoder, device, model_input_size = result

    # 2. Ekstraktuje landmarks
    landmarks = extract_landmarks_from_video(video_path, max_frames)
    if landmarks is None:
        return

    # 2.5. Sprawdzanie widoczności kluczowych części ciała
    visibility_check = check_landmark_visibility(landmarks)

    if not visibility_check['full_body_visible']:
        print("\n" + "!" * 80)
        print("OSTRZEŻENIE: NIEPEŁNA SYLWETKA W KADRZE")
        print("!" * 80)

        if not visibility_check['lower_body_visible']:
            print("\n[!] BRAK DOLNEJ CZĘŚCI CIAŁA (nogi, biodra, kostki)")
            print("    Model był trenowany na pełnych sylwetkach!")
            print("    Klasyfikacja może być NIEPRAWIDŁOWA")

        if not visibility_check['upper_body_visible']:
            print("\n[!] BRAK GÓRNEJ CZĘŚCI CIAŁA (ramiona, łokcie, nadgarstki)")

        if visibility_check['missing_parts']:
            print(f"\n[!] Niewidoczne części ({len(visibility_check['missing_parts'])}):")
            for i, part in enumerate(visibility_check['missing_parts'][:5], 1):
                print(f"    {i}. {part}")
            if len(visibility_check['missing_parts']) > 5:
                print(f"    ... i {len(visibility_check['missing_parts'])-5} więcej")

        print("\n[!] ROZWIĄZANIE:")
        print("    1. Nagraj wideo z PEŁNĄ sylwetką (głowa do stóp)")
        print("    2. Ustaw kamerę dalej aby cała sylwetka była widoczna")
        print("    3. Upewnij się że obie strony ciała są w kadrze")
        print("\n" + "!" * 80 + "\n")

    else:
        print("\n[OK] Pełna sylwetka w kadrze - model powinien dobrze klasyfikować")

    # 3. Klasyfikuj
    result = classify_exercise_lstm(landmarks, model, label_encoder, device, max_frames, model_input_size)
    result['visibility_check'] = visibility_check
    result['landmarks'] = landmarks  # Zapisanie landmarks dla opcjonalnej analizy formy

    print("PODSUMOWANIE")
    print(f"Rozpoznane cwiczenie: {result['predicted_class']}")
    print(f"Pewnosc: {result['confidence']*100:.2f}%")
    print(f"Wykorzystano klatek: {result['num_frames']}/{max_frames}")

    return result


def analyze_video_with_form(video_path, max_frames=300, reference_file=None):
    """
    Analizuje wideo: rozpoznaje cwiczenie + analizuje forme
    """
    # 1. Najpierw rozpoznaje cwiczenie
    result = analyze_video_lstm(video_path, max_frames)

    if result is None:
        return

    # 2. Analiza formy

    print("ANALIZA FORMY CWICZENIA")

    # Domyślna ścieżka do pliku referencyjnego
    if reference_file is None:
        project_root = Path(__file__).parent.parent.parent
        reference_file = project_root / 'data' / 'references' / 'exercise_references.pkl'

    if not Path(reference_file).exists():
        print(f"\nBLAD: Brak pliku referencyjnego: {reference_file}")
        return result

    form_analysis = compare_with_reference(
        result['landmarks'],
        result['predicted_class'],
        reference_file
    )

    if 'error' in form_analysis:
        print(f"\nBLAD: {form_analysis['error']}")
        if 'available_exercises' in form_analysis:
            print(f"Dostepne cwiczenia: {form_analysis['available_exercises']}")
    else:
        print()
        report = format_analysis_report(form_analysis)
        print(report)

        # Zapisz raport
        video_name = Path(video_path).stem
        report_file = f"form_analysis_{video_name}_{result['predicted_class']}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\nRaport analizy formy zapisany: {report_file}")

        result['form_analysis'] = form_analysis

        # Generuje feedback Ollama 
        try:
            from ollama_feedback import generate_feedback_with_ollama

            print("\n" + "=" * 80)
            print("FEEDBACK OD TRENERA (Ollama LLM)")
            print("=" * 80)
            print(f"  Generowanie feedbacku (model: llama3)...")
            print(f"  (Może potrwać 10-30s przy pierwszym uruchomieniu)")
            print()

            ollama_feedback = generate_feedback_with_ollama(form_analysis, result['predicted_class'])

            if ollama_feedback:
                print()
                for line in ollama_feedback.split('\n'):
                    print(f"  {line}")
                print()

                result['ollama_feedback'] = ollama_feedback

                # Dopisz do raportu tekstowego
                with open(report_file, 'a', encoding='utf-8') as f:
                    f.write("\n\n")
                    f.write("=" * 80 + "\n")
                    f.write("FEEDBACK OD TRENERA (Ollama LLM)\n")
                    f.write("=" * 80 + "\n\n")
                    for line in ollama_feedback.split('\n'):
                        f.write(f"  {line}\n")
                    f.write("\n")
                print(f"Raport zaktualizowany z feedbackiem Ollama: {report_file}")
            else:
                print("  [INFO] Nie udało się wygenerować feedbacku Ollama")
                print("  Upewnij się że Ollama jest uruchomiona:")
    
        except ImportError:
            pass  # ollama_feedback.py nie istnieje
        except Exception as e:
            print(f"\n[INFO] Nie można wygenerować feedbacku Ollama: {e}")

    return result


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Użycie:")
        print("  python excercise_analyzer.py <ścieżka_do_wideo>                   # analiza pojedynczego wideo")
        print("  python excercise_analyzer.py <ścieżka_do_wideo> --analyze-form    # analiza + sprawdzenie formy")
        print()
        print("Model: LSTM HYBRID (197 cech: 65 bio + 132 raw)")
        print()
        print("Analiza formy:")
        print("  --analyze-form  - porownuje wykonanie z referencyjnymi wzorcami")
        print("                    (wymaga pliku exercise_references.pkl)")
        sys.exit(1)

    # Parsuj argumenty
    analyze_form = '--analyze-form' in sys.argv
    video_path = sys.argv[1]

    if analyze_form:
        # Analiza z porownaniem formy
        analyze_video_with_form(video_path, max_frames=300)
    else:
        # Tylko klasyfikacja
        analyze_video_lstm(video_path, max_frames=300)
