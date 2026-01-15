"""
Ekstrakcja pose landmarks z filmów przy użyciu MediaPipe.
"""

import cv2
import numpy as np
import mediapipe as mp
import pickle
from pathlib import Path
from tqdm import tqdm


def extract_landmarks(video_path):
    """
    Ekstraktuje landmarks z wideo.
    """
    mp_pose = mp.solutions.pose # mediapipe dla ciala
    pose = mp_pose.Pose(
        min_detection_confidence=0.3, # pewmosc modelu
        min_tracking_confidence=0.3, # sledzenie miedzy klatkami
        model_complexity=1 # srednia szybkosz i srednia dokladnosc
    )

    cap = cv2.VideoCapture(str(video_path)) # czytanie filmow klatka po klatcer
    landmarks_list = []

    # przechodzenie po klatkach
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # BGR -> RGB
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image) # wykrywanie pozy

        # wyciaganie landmarkow
        if results.pose_landmarks:
            landmarks = []
            for lm in results.pose_landmarks.landmark:
                landmarks.append([lm.x, lm.y, lm.z, lm.visibility])
            landmarks_list.append(landmarks)
        else:
            # brak detekcji - NaN
            landmarks_list.append(np.full((33, 4), np.nan)) 

    cap.release()
    pose.close()

    return np.array(landmarks_list)


def process_dataset(
    dataset_dir='data/processed/preprocessed_dataset',
    output_path='data/processed/landmarks_dataset_final.pkl'
):
    """
    Przetwarza cały dataset i zapisuje do jednego pliku .pkl
    """
    dataset_path = Path(dataset_dir)
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}

    # znajdowanie wszystkie filmy
    video_files = []
    for exercise_dir in dataset_path.iterdir():
        if exercise_dir.is_dir():
            for video_file in exercise_dir.iterdir():
                if video_file.suffix.lower() in video_extensions:
                    video_files.append((exercise_dir.name, video_file))

    print(f" znaleziono {len(video_files)} filmow")

    data = {}
    processed = 0
    failed = 0

    for exercise_name, video_file in tqdm(video_files):
        try:
            # ekstrakcja
            landmarks = extract_landmarks(video_file)

            # klucz: nazwa_cwiczenia_numer
            key = f"{exercise_name}_{video_file.stem}"
            data[key] = {
                'landmarks': landmarks,
                'label': exercise_name,
                'source': 'mediapipe_landmarks'
            }

            processed += 1
        except Exception as e:
            print(f"Blad: {video_file} - {e}")
            failed += 1

    # zapisz do jednego pliku pkl
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)

    print(f"Przetworzono: {processed}")
    print(f"Bledy: {failed}")
    print(f"Zapisano do: {output_path}")


if __name__ == "__main__":
    process_dataset()
