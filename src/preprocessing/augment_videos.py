"""
Augmentacja filmów - zmiana jasności, kontrastu, nasycenia, odcienia.
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random


def adjust_brightness(frame, factor):
    """Zmienia jasność klatki."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255) # mnozenie przez wspolczynnik i obciecie do 255
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def adjust_contrast(frame, factor):
    """Zmienia kontrast klatki."""
    img_float = frame.astype(np.float32)
    mean = img_float.mean(axis=(0, 1), keepdims=True) # obliczanie sredniej wartosci pikseli
    img_contrasted = (img_float - mean) * factor + mean 
    return np.clip(img_contrasted, 0, 255).astype(np.uint8)


def adjust_saturation(frame, factor):
    """Zmienia nasycenie kolorów."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def adjust_hue(frame, shift):
    """Przesuwa odcień (hue)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 0] = (hsv[:, :, 0] + int(shift * 179 / 360)) % 180 # przesuniecie na kole odcieni
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def augment_video(video_path, output_path):
    """
    Augmentuje film losową transformacją.
    """
    # jedna klatka
    cap = cv2.VideoCapture(str(video_path)) 

    # zapisuje parametry filmu
    fps = cap.get(cv2.CAP_PROP_FPS) # pobieranie klatek na sekunde
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # losowy typ augmentacji i parametr
    aug_type = random.choice(['brightness', 'contrast', 'saturation', 'hue'])
    factor = random.uniform(0.7, 1.3) # losowanie parametrow
    shift = random.uniform(-30, 30) # losowanie przesuniecia dla hue (stopnie)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if aug_type == 'brightness':
            augmented = adjust_brightness(frame, factor)
        elif aug_type == 'contrast':
            augmented = adjust_contrast(frame, factor)
        elif aug_type == 'saturation':
            augmented = adjust_saturation(frame, factor)
        else:
            augmented = adjust_hue(frame, shift)

        out.write(augmented)

    cap.release()
    out.release()


def augment_dataset(
    dataset_dir='data/processed/preprocessed_dataset',
    target_count=150
):
    """
    Augmentuje dataset aby wyrównać liczbę filmów.
    """
    dataset_path = Path(dataset_dir)
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv'}

    # liczenie filmow na cwiczenie
    exercise_counts = {}
    for exercise_dir in dataset_path.iterdir():
        if exercise_dir.is_dir():
            videos = [f for f in exercise_dir.iterdir() if f.suffix.lower() in video_extensions]
            if videos:
                exercise_counts[exercise_dir.name] = len(videos)

    print(f"Znaleziono {len(exercise_counts)} cwiczen")

    total_augmented = 0

    for exercise_name, current_count in tqdm(exercise_counts.items()):
        if current_count >= target_count:
            continue

        needed = target_count - current_count # jakie cwiczernia potrzebuja augumentacji
        exercise_dir = dataset_path / exercise_name
        videos = [f for f in exercise_dir.iterdir() if f.suffix.lower() in video_extensions]

        aug_count = 0
        for video_file in videos:
            if aug_count >= needed:
                break

            # nazwa augmentowanego pliku
            output_name = f"{video_file.stem}_aug{aug_count}{video_file.suffix}"
            output_path = exercise_dir / output_name

            try:
                augment_video(video_file, output_path)
                aug_count += 1
                total_augmented += 1
            except Exception as e:
                print(f"Blad: {video_file} - {e}")

    print(f"\nAugmentowano: {total_augmented} filmow")


if __name__ == "__main__":
    augment_dataset()
