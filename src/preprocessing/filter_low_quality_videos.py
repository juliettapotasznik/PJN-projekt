"""
Filtruje filmy z niską widocznością osoby na podstawie landmarków.
"""

import pickle
import numpy as np


def filter_low_quality_videos(
    landmarks_path='data/processed/landmarks_dataset_final.pkl',
    min_visibility=0.5
):
    """
    Filtruje filmy z niską widocznością osoby.

    """

    # wczytuje landmarki
    with open(landmarks_path, 'rb') as f:
        data = pickle.load(f)

    removed = []
    kept = {}

    # filtruje na podstawie visibility
    for key, sample in data.items():
        landmarks = sample['landmarks']  # shape: (frames, 33, 4)

        # średnia visibility ze wszystkich klatek i punktów w filmie
        visibility = landmarks[:, :, 3]  # 4. kolumna = visibility
        avg_visibility = np.mean(visibility)

        if avg_visibility < min_visibility:
            removed.append((key, avg_visibility))
            print(f" usunieto {key} (visibility: {avg_visibility:.2f})")
        else:
            kept[key] = sample

    # zapisuje przefiltrowane dane
    with open(landmarks_path, 'wb') as f:
        pickle.dump(kept, f)

    # podsumowanie
    print(f"Usunieto {len(removed)}")
    print(f"Zostawiono {len(kept)}")


if __name__ == "__main__":
    filter_low_quality_videos()
