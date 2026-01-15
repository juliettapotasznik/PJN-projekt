"""
Ekstrakcja cech biomechanicznych z landmarks MediaPipe
Przekształca surowe (x,y,z) w znaczące cechy ruchu
"""

import numpy as np


def calculate_angle(p1, p2, p3):
    """
    Kąt między trzema punktami (p2 = wierzchołek)
    Do obliczania kąta w stawie 
    """
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)

    # obliczanie cosinusu kata w zgieciu
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)

    # cosinus ma wartosci piedzy -1  a 1
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    # zamiana cosinusa na radiany
    angle = np.arccos(cos_angle)

    # konwersja na stopnie
    return np.degrees(angle)


def calculate_distance(p1, p2):
    """Odległość między dwoma punktami"""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def extract_biomechanical_features_per_frame(landmarks_frame):
    """
    Ekstraktuje 50+ cech biomechanicznych z jednej klatki
    """

    # Indeksy punktów MediaPipe
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    NOSE = 0

    features = []

    # === 1. KĄTY STAWÓW (10 cech) ===

    # Barki 
    left_shoulder_angle = calculate_angle(
        landmarks_frame[LEFT_HIP][:3],
        landmarks_frame[LEFT_SHOULDER][:3],
        landmarks_frame[LEFT_ELBOW][:3]
    )
    right_shoulder_angle = calculate_angle(
        landmarks_frame[RIGHT_HIP][:3],
        landmarks_frame[RIGHT_SHOULDER][:3],
        landmarks_frame[RIGHT_ELBOW][:3]
    )
    features.extend([left_shoulder_angle, right_shoulder_angle])

    # Łokcie 
    left_elbow_angle = calculate_angle(
        landmarks_frame[LEFT_SHOULDER][:3],
        landmarks_frame[LEFT_ELBOW][:3],
        landmarks_frame[LEFT_WRIST][:3]
    )
    right_elbow_angle = calculate_angle(
        landmarks_frame[RIGHT_SHOULDER][:3],
        landmarks_frame[RIGHT_ELBOW][:3],
        landmarks_frame[RIGHT_WRIST][:3]
    )
    features.extend([left_elbow_angle, right_elbow_angle])

    # Biodra 
    left_hip_angle = calculate_angle(
        landmarks_frame[LEFT_SHOULDER][:3],
        landmarks_frame[LEFT_HIP][:3],
        landmarks_frame[LEFT_KNEE][:3]
    )
    right_hip_angle = calculate_angle(
        landmarks_frame[RIGHT_SHOULDER][:3],
        landmarks_frame[RIGHT_HIP][:3],
        landmarks_frame[RIGHT_KNEE][:3]
    )
    features.extend([left_hip_angle, right_hip_angle])

    # Kolana 
    left_knee_angle = calculate_angle(
        landmarks_frame[LEFT_HIP][:3],
        landmarks_frame[LEFT_KNEE][:3],
        landmarks_frame[LEFT_ANKLE][:3]
    )
    right_knee_angle = calculate_angle(
        landmarks_frame[RIGHT_HIP][:3],
        landmarks_frame[RIGHT_KNEE][:3],
        landmarks_frame[RIGHT_ANKLE][:3]
    )
    features.extend([left_knee_angle, right_knee_angle])

    # Tułów 
    mid_hip = (landmarks_frame[LEFT_HIP][:3] + landmarks_frame[RIGHT_HIP][:3]) / 2
    mid_shoulder = (landmarks_frame[LEFT_SHOULDER][:3] + landmarks_frame[RIGHT_SHOULDER][:3]) / 2
    torso_vector = mid_shoulder - mid_hip # wektor tlowia
    vertical_vector = np.array([0, -1, 0]) # wektor pionowy

    cos_torso = np.dot(torso_vector, vertical_vector) / (np.linalg.norm(torso_vector) * np.linalg.norm(vertical_vector) + 1e-6)
    cos_torso = np.clip(cos_torso, -1.0, 1.0)
    torso_angle = np.degrees(np.arccos(cos_torso))
    features.append(torso_angle) # kat nachylenia tlowia

    # === 2. POZYCJE WZGLĘDNE (15 cech) ===

    # Wysokość nadgarstkow względem bioder
    left_hand_height = landmarks_frame[LEFT_WRIST][1] - mid_hip[1]
    right_hand_height = landmarks_frame[RIGHT_WRIST][1] - mid_hip[1]
    features.extend([left_hand_height, right_hand_height])

    # Wysokość łokci względem barków
    left_elbow_height = landmarks_frame[LEFT_ELBOW][1] - landmarks_frame[LEFT_SHOULDER][1]
    right_elbow_height = landmarks_frame[RIGHT_ELBOW][1] - landmarks_frame[RIGHT_SHOULDER][1]
    features.extend([left_elbow_height, right_elbow_height])

    # Rozstaw rąk 
    hand_width = calculate_distance(
        landmarks_frame[LEFT_WRIST][:3],
        landmarks_frame[RIGHT_WRIST][:3]
    )
    features.append(hand_width)

    # Rozstaw łokci
    elbow_width = calculate_distance(
        landmarks_frame[LEFT_ELBOW][:3],
        landmarks_frame[RIGHT_ELBOW][:3]
    )
    features.append(elbow_width)

    # Rozstaw barków 
    shoulder_width = calculate_distance(
        landmarks_frame[LEFT_SHOULDER][:3],
        landmarks_frame[RIGHT_SHOULDER][:3]
    )
    features.append(shoulder_width)

    # Rozstaw bioder
    hip_width = calculate_distance(
        landmarks_frame[LEFT_HIP][:3],
        landmarks_frame[RIGHT_HIP][:3]
    )
    features.append(hip_width)

    # Rozstaw kolan
    knee_width = calculate_distance(
        landmarks_frame[LEFT_KNEE][:3],
        landmarks_frame[RIGHT_KNEE][:3]
    )
    features.append(knee_width)

    # Rozstaw kostek (feet width)
    ankle_width = calculate_distance(
        landmarks_frame[LEFT_ANKLE][:3],
        landmarks_frame[RIGHT_ANKLE][:3]
    )
    features.append(ankle_width)

    # Wysokość bioder 
    hip_height = mid_hip[1] # bierzemy tylko y czyli wysokosc
    features.append(hip_height)

    # Wysokość głowy
    head_height = landmarks_frame[NOSE][1]
    features.append(head_height)

    # Odległość głowa-biodra 
    head_hip_distance = calculate_distance(
        landmarks_frame[NOSE][:3],
        mid_hip
    )
    features.append(head_hip_distance)

    # === 3. SYMETRIA L/R (5 cech) ===

    # obliczanie wartosci bezwzglednych 
    shoulder_symmetry = abs(left_shoulder_angle - right_shoulder_angle)
    elbow_symmetry = abs(left_elbow_angle - right_elbow_angle)
    hip_symmetry = abs(left_hip_angle - right_hip_angle)
    knee_symmetry = abs(left_knee_angle - right_knee_angle)
    hand_height_symmetry = abs(left_hand_height - right_hand_height)

    features.extend([
        shoulder_symmetry,
        elbow_symmetry,
        hip_symmetry,
        knee_symmetry,
        hand_height_symmetry
    ])

    # === 4.    WSKAZNIK PLASZCZYZNY RUCHU (5 cech) ===

    # Czy ruch pionowy? (vertical push/pull)
    vertical_arms = (left_hand_height + right_hand_height) / 2
    features.append(vertical_arms)

    # Czy ruch poziomy? (horizontal push/pull)
    # Głębokość rąk 
    left_hand_depth = landmarks_frame[LEFT_WRIST][2]
    right_hand_depth = landmarks_frame[RIGHT_WRIST][2]
    avg_hand_depth = (left_hand_depth + right_hand_depth) / 2
    features.append(avg_hand_depth)

    # Czy hip hinge? (biodra w tyle, tułów pochylony)
    hip_backward = (landmarks_frame[LEFT_HIP][2] + landmarks_frame[RIGHT_HIP][2]) / 2
    features.append(hip_backward)

    # Czy squat? (biodra nisko, kolana zgięte)
    squat_indicator = hip_height * (180 - (left_knee_angle + right_knee_angle) / 2)
    features.append(squat_indicator)

    # Czy curl? (łokcie blisko ciała, duży zakres elbow flexion)
    curl_indicator = elbow_width * (180 - (left_elbow_angle + right_elbow_angle) / 2)
    features.append(curl_indicator)

    # === 5. VISIBILITY (suma widoczności kluczowych punktów) ===

    key_points_visibility = (
        landmarks_frame[LEFT_WRIST][3] +
        landmarks_frame[RIGHT_WRIST][3] +
        landmarks_frame[LEFT_ELBOW][3] +
        landmarks_frame[RIGHT_ELBOW][3] +
        landmarks_frame[LEFT_HIP][3] +
        landmarks_frame[RIGHT_HIP][3] +
        landmarks_frame[LEFT_KNEE][3] +
        landmarks_frame[RIGHT_KNEE][3]
    ) / 8
    features.append(key_points_visibility)

    return np.array(features, dtype=np.float32)


def extract_biomechanical_features_sequence(landmarks_sequence):
    """
    Ekstraktuje cechy dla całej sekwencji + cechy temporalne(jak ruch sie zmienia w czasie)

    """

    num_frames = landmarks_sequence.shape[0]

    # Ekstraktuj cechy dla każdej klatki
    frame_features = []
    for i in range(num_frames):
        features = extract_biomechanical_features_per_frame(landmarks_sequence[i])
        frame_features.append(features)

    frame_features = np.array(frame_features)  # (num_frames, 50)

    # === CECHY TEMPORALNE (15 cech) ===

    temporal_features = []

    # 1. ROM (Range of Motion) - dla kluczowych stawów (5 cech)
    # Kolumny 0-1 (0:2) = kąty lewego i prawego ramienia
    shoulder_rom = np.max(frame_features[:, 0:2], axis=0) - np.min(frame_features[:, 0:2], axis=0)
    elbow_rom = np.max(frame_features[:, 2:4], axis=0) - np.min(frame_features[:, 2:4], axis=0)
    hip_rom = np.max(frame_features[:, 4:6], axis=0) - np.min(frame_features[:, 4:6], axis=0)
    knee_rom = np.max(frame_features[:, 6:8], axis=0) - np.min(frame_features[:, 6:8], axis=0)

    temporal_features.extend([
        np.mean(shoulder_rom),
        np.mean(elbow_rom),
        np.mean(hip_rom),
        np.mean(knee_rom),
        np.std(frame_features[:, 8])  # zmiany katow tlowia
    ])

    # 2. Prędkości (velocities) - dla kluczowych cech (5 cech)
    if num_frames > 1:
        # poruszanie sie gora dol 
        hand_height_velocity = np.mean(np.abs(np.diff(frame_features[:, 9:11], axis=0)))
        hip_height_velocity = np.mean(np.abs(np.diff(frame_features[:, 21], axis=0)))
        elbow_angle_velocity = np.mean(np.abs(np.diff(frame_features[:, 2:4], axis=0)))
        knee_angle_velocity = np.mean(np.abs(np.diff(frame_features[:, 6:8], axis=0)))
        torso_angle_velocity = np.mean(np.abs(np.diff(frame_features[:, 8], axis=0)))
    else:
        hand_height_velocity = 0.0
        hip_height_velocity = 0.0
        elbow_angle_velocity = 0.0
        knee_angle_velocity = 0.0
        torso_angle_velocity = 0.0

    temporal_features.extend([
        hand_height_velocity,
        hip_height_velocity,
        elbow_angle_velocity,
        knee_angle_velocity,
        torso_angle_velocity
    ])

    # 3. Statystyki sekwencji (5 cech)
    temporal_features.extend([
        np.mean(frame_features[:, 9:11]),  # Średnia wysokość rąk
        np.mean(frame_features[:, 21]),     # Średnia wysokość bioder
        np.mean(frame_features[:, 14]),     # Średni rozstaw rąk
        np.mean(frame_features[:, 19]),     # Średni rozstaw kostek
        np.mean(frame_features[:, 30:35])   # Średnia symetria L/R
    ])

    # dodaje temporal features do każdej klatki 
    temporal_features_array = np.array(temporal_features, dtype=np.float32)
    temporal_features_repeated = np.tile(temporal_features_array, (num_frames, 1))

    # polaczenie frame features + temporal features
    combined_features = np.concatenate([frame_features, temporal_features_repeated], axis=1)

    return combined_features  # (num_frames, 65)




