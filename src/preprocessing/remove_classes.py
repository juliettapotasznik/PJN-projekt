import os
import shutil

# scieszka do finalnego datasetu
DATASET_DIR = r"J:\GitHub\PJN-projekt\data\processed\preprocessed_dataset"

# próg minimalnej liczby filmików
MIN_VIDEOS = 90

# rozszezenia filmow
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

def count_videos_in_folder(folder_path: str) -> int:
    """Zlicza pliki video w danym folderze."""
    count = 0
    for f in os.listdir(folder_path):
        fp = os.path.join(folder_path, f)
        if os.path.isfile(fp):
            ext = os.path.splitext(f)[1].lower()
            if ext in VIDEO_EXTS:
                count += 1
    return count


removed = []
kept = []

for folder_name in os.listdir(DATASET_DIR):
    folder_path = os.path.join(DATASET_DIR, folder_name)

    # bierzemy tylko foldery
    if not os.path.isdir(folder_path):
        continue

    # liczy video
    num_videos = count_videos_in_folder(folder_path)

    # foldery z < 90 filmami
    should_remove = (num_videos < MIN_VIDEOS)

    if should_remove:
        shutil.rmtree(folder_path) # usuwanie folderu
        removed.append((folder_name, num_videos))
        print(f" usunieto {folder_name} ({num_videos} filmow)")
    else:
        kept.append((folder_name, num_videos))
        print(f"zatrzymano {folder_name} ({num_videos} filmow)")


print(f"Usunieto folderow: {len(removed)}")
print(f"Zostawiono folderow: {len(kept)}")


