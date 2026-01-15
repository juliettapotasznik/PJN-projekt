"""
Tworzy dataset referencyjny z średnimi wartościami biomechanicznymi
dla każdego ćwiczenia na podstawie dobrych form wykonania.
"""

import numpy as np
import pickle
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from extract_biomechanical_features import extract_biomechanical_features_sequence


def calculate_reference_biomechanics(landmarks_sequence):
    """
    Oblicza referencyjne metryki biomechaniczne z sekwencji landmarks
    Używa extract_biomechanical_features_sequence() zamiast duplikować kod

    """
    num_frames = landmarks_sequence.shape[0]


    features = extract_biomechanical_features_sequence(landmarks_sequence)
    # features.shape = (T, 65)
    # Kolejność cech (z extract_biomechanical_features.py):
    # 0-1: left_shoulder, right_shoulder angles
    # 2-3: left_elbow, right_elbow angles
    # 4-5: left_hip, right_hip angles
    # 6-7: left_knee, right_knee angles
    # 8: torso angle
    # 9-12: distances (stance_width, arm_span, hip_height, shoulder_height)
    # 13-16: symmetry (shoulder, elbow, hip, knee)
    # 17-49: temporal features (33 features)
    # 50-64: other features (ROM, velocities, etc.)

    # Funkcja pomocnicza do obliczania statystyk
    def get_stats(values):
        arr = np.array(values)
        return {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'range': float(np.max(arr) - np.min(arr)),
            'q25': float(np.percentile(arr, 25)),
            'median': float(np.percentile(arr, 50)),
            'q75': float(np.percentile(arr, 75))
        }

    # wyciagamy kolumny z features (per-frame features z indeksów 0-16)
    left_shoulder_angles = features[:, 0]
    right_shoulder_angles = features[:, 1]
    left_elbow_angles = features[:, 2]
    right_elbow_angles = features[:, 3]
    left_hip_angles = features[:, 4]
    right_hip_angles = features[:, 5]
    left_knee_angles = features[:, 6]
    right_knee_angles = features[:, 7]
    torso_angles = features[:, 8]

    # Odległości
    stance_width = features[:, 9]
    arm_span = features[:, 10]
    hip_heights = features[:, 11]
    shoulder_heights = features[:, 12]

    # Symetrie (
    shoulder_symmetry = features[:, 13]
    elbow_symmetry = features[:, 14]
    hip_symmetry = features[:, 15]
    knee_symmetry = features[:, 16]

    return {
        'joint_angles': {
            'left_shoulder': get_stats(left_shoulder_angles),
            'right_shoulder': get_stats(right_shoulder_angles),
            'left_elbow': get_stats(left_elbow_angles),
            'right_elbow': get_stats(right_elbow_angles),
            'left_hip': get_stats(left_hip_angles),
            'right_hip': get_stats(right_hip_angles),
            'left_knee': get_stats(left_knee_angles),
            'right_knee': get_stats(right_knee_angles),
            'torso': get_stats(torso_angles)
        },
        'positions': {
            'hip_height': get_stats(hip_heights),
            'stance_width': get_stats(stance_width),
            'arm_span': get_stats(arm_span),
            'shoulder_height': get_stats(shoulder_heights)
        },
        'symmetry': {
            'shoulder_lr_diff': {
                'mean': float(np.mean(shoulder_symmetry)),
                'max': float(np.max(shoulder_symmetry))
            },
            'elbow_lr_diff': {
                'mean': float(np.mean(elbow_symmetry)),
                'max': float(np.max(elbow_symmetry))
            },
            'hip_lr_diff': {
                'mean': float(np.mean(hip_symmetry)),
                'max': float(np.max(hip_symmetry))
            },
            'knee_lr_diff': {
                'mean': float(np.mean(knee_symmetry)),
                'max': float(np.max(knee_symmetry))
            }
        },
        'num_frames': num_frames
    }


def create_reference_dataset(landmarks_dir='reference_landmarks', output_file='exercise_references.pkl'):
    """
    Tworzy dataset referencyjny - średnie wartości dla każdego ćwiczenia

    """
    landmarks_path = Path(landmarks_dir)

    if not landmarks_path.exists():
        print(f"Błąd: Folder {landmarks_dir}/ nie istnieje!")
        return

    print("TWORZENIE REFERENCE DATASET")
    print(f"\nFolder wejściowy: {landmarks_dir}/")
    print(f"Plik wyjściowy: {output_file}\n")

    # zbiera wszystkie landmarks dla każdego ćwiczenia
    exercise_landmarks = defaultdict(list)

    exercise_folders = [f for f in landmarks_path.iterdir() if f.is_dir()]

    print(f"Znaleziono {len(exercise_folders)} ćwiczeń\n")

    # wczytuje wszystkie landmarks
    for exercise_folder in exercise_folders:
        exercise_name = exercise_folder.name
        npy_files = list(exercise_folder.glob('*.npy'))

        print(f"  {exercise_name}: {len(npy_files)} filmów")

        for npy_file in npy_files:
            try:
                landmarks = np.load(npy_file)

                # sprawdzanie czy nie ma NaN
                if np.isnan(landmarks).any():
                    print(f"    OSTRZEŻENIE: Pomijam {npy_file.name} (zawiera NaN)")
                    continue

                exercise_landmarks[exercise_name].append(landmarks)

            except Exception as e:
                print(f"    BŁĄD: {npy_file.name}: {e}")

    if len(exercise_landmarks) == 0:
        print("\nBłąd: Nie wczytano żadnych landmarks!")
        return

    print("OBLICZANIE REFERENCYJNYCH METRYK")

    # obliczanie średnie dla każdego ćwiczenia
    references = {}

    for exercise_name, landmarks_list in tqdm(exercise_landmarks.items(), desc="Przetwarzanie"):
        print(f"\n{exercise_name}:")
        print(f"  Liczba filmów: {len(landmarks_list)}")

        # polaczenie wszystkich sekwencji w jedną (concatenate)
        all_landmarks = np.concatenate(landmarks_list, axis=0)
        print(f"  Łącznie klatek: {all_landmarks.shape[0]}")

        # obliczanie metryki referencyjnej
        ref_metrics = calculate_reference_biomechanics(all_landmarks)

        # zapisanie surowe landmarks (dla wizualizacji)
        references[exercise_name] = {
            'metrics': ref_metrics,
            'sample_landmarks': landmarks_list[0],  
            'num_videos': len(landmarks_list),
            'total_frames': all_landmarks.shape[0]
        }

    print(f"Zapisywanie do {output_file}")

    with open(output_file, 'wb') as f:
        pickle.dump(references, f)

    file_size = Path(output_file).stat().st_size / 1024 / 1024

    print(f"\nZapisano {len(references)} cwiczen")
    print(f"Rozmiar pliku: {file_size:.2f} MB")

    print("PODSUMOWANIE")

    for exercise_name, data in references.items():
        print(f"\n{exercise_name}:")
        print(f"  Filmów: {data['num_videos']}")
        print(f"  Klatek: {data['total_frames']}")

if __name__ == '__main__':
    create_reference_dataset('reference_landmarks', 'exercise_references.pkl')