"""
Preprocessing filmów - standaryzacja rozdzielczości i FPS.

Przekształca wszystkie filmy do:
- Rozdzielczość: 224x224 (z zachowaniem aspect ratio przez padding)
- FPS: 30 (resample)
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import mediapipe as mp


class VideoPreprocessor:
    """
    Preprocessor filmów - standaryzacja rozdzielczości i FPS.
    """

    def __init__(self, target_size=224, target_fps=30):
        self.target_size = target_size
        self.target_fps = target_fps

        # MediaPipe Pose do walidacji
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
            model_complexity=0
        )

    def resize_with_padding(self, frame):
        """Resize i dodanie czarnych paskow."""

        # bierfzemy tylko wysokosc i szerogosc bez kolorow
        h, w = frame.shape[:2]

        # skalowanie
        scale = self.target_size / max(h, w) # wyznaczanie wspolczynnika skalowalnosci
        new_h, new_w = int(h * scale), int(w * scale)

        # srednia 4 najblizszych pikseli
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # padding do kwadratu
        canvas = np.zeros((self.target_size, self.target_size, 3), dtype=np.uint8)

        # wycentrowanie
        y_offset = (self.target_size - new_h) // 2
        x_offset = (self.target_size - new_w) // 2

        # dodawanie klatki do paddingu
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        return canvas

    def validate_person_in_frame(self, frame):
        """Sprawdza czy w klatce jest wykrywana osoba."""
        try:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks:
                visibilities = [lm.visibility for lm in results.pose_landmarks.landmark]
                avg_visibility = np.mean(visibilities)
                return True, float(avg_visibility)
            else:
                return False, 0.0
        except Exception: # jezeli sie nie uda uznajemy ze osoba jest widoczna
            return True, 1.0

    def process_video(self, input_path, output_path):
        """Przetwarza pojedynczy film."""
        try:
            cap = cv2.VideoCapture(str(input_path))

            if not cap.isOpened():
                return None

            # parametry zrodlowe
            src_fps = cap.get(cv2.CAP_PROP_FPS) #ilosc klatek na sekunde
            src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) #generalna ilosc klatek

            # obliczanie klatek po resample
            duration = src_frames / src_fps if src_fps > 0 else 0 # dlugosc filmu
            target_frames = int(duration * self.target_fps)

            # co ktora klatke brac
            frame_indices = np.linspace(0, src_frames - 1, target_frames, dtype=int)

            # tworzenie folderu wyjsciowego
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # VideoWriter
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(
                str(output_path),
                fourcc,
                self.target_fps,
                (self.target_size, self.target_size)
            )

            # przetwarzanie klatek
            frame_idx = 0
            processed_frames = 0

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                if frame_idx in frame_indices:
                    processed_frame = self.resize_with_padding(frame)
                    out.write(processed_frame)
                    processed_frames += 1

                frame_idx += 1

            cap.release()
            out.release()

            return {'success': True, 'frames': processed_frames}

        except Exception as e:
            print(f"Blad przetwarzania {input_path.name}: {e}")
            return None


def process_dataset(
    source_dir='datasetv2',
    output_dir='data/processed/preprocessed_dataset',
    target_size=224,
    target_fps=30
):
    """Przetwarza cały dataset."""
    source_path = Path(source_dir)
    output_path = Path(output_dir)

    if not source_path.exists():
        print(f"Folder {source_dir}/ nie istnieje!")
        return

    output_path.mkdir(parents=True, exist_ok=True)

    # znajdowanie filmow
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}
    video_files = []

    for exercise_dir in sorted(source_path.iterdir()):
        if exercise_dir.is_dir():
            for video_file in exercise_dir.iterdir():
                if video_file.suffix.lower() in video_extensions:
                    video_files.append((exercise_dir.name, video_file))

    print(f"Znaleziono {len(video_files)} filmow")

    preprocessor = VideoPreprocessor(
        target_size=target_size,
        target_fps=target_fps
    )

    processed = 0
    failed = 0

    for exercise_name, video_path in tqdm(video_files):
        output_video_path = output_path / exercise_name / video_path.name

        stats = preprocessor.process_video(video_path, output_video_path)

        if stats:
            processed += 1
        else:
            failed += 1

    print(f"\nPrzetworzono: {processed}")
    print(f"Bledy: {failed}")


if __name__ == "__main__":
    process_dataset()
