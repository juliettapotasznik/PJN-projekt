# Importy bibliotek standardowych
import pickle  # Wczytywanie zapisanych datasetu i label encodera
import numpy as np  # Operacje na tablicach numerycznych
import torch  # Framework PyTorch do deep learningu
import torch.nn as nn  # Moduły sieci neuronowych (LSTM, Linear, etc.)
import torch.optim as optim  # Optymalizatory (AdamW)
from torch.utils.data import Dataset, DataLoader  # Zarządzanie danymi treningowymi
from sklearn.model_selection import train_test_split  # Podział train/val
from sklearn.preprocessing import LabelEncoder  # Konwersja nazw ćwiczeń na liczby
import matplotlib.pyplot as plt  # Rysowanie wykresów historii treningu
from tqdm import tqdm  # Paski postępu
import argparse  # Parsowanie argumentów z linii poleceń
import os  # Operacje na plikach i ścieżkach
from extract_biomechanical_features import extract_biomechanical_features_sequence  # Ekstrakcja cech bio


class ExerciseDataset(Dataset):
    """
    PyTorch Dataset dla sekwencji landmarks z wideo ćwiczeń

    Obsługuje wideo o różnych długościach poprzez padding do max_frames.
    Każda sekwencja jest paddowana lub przycinana do stałej długości.
    """
    def __init__(self, features_list, labels_list, max_frames=300, feature_mode='raw'):
        """
        Args:
            features_list: Lista numpy arrays (num_frames, num_features)
            labels_list: Lista numerycznych labeli (0-5 dla 6 klas ćwiczeń)
            max_frames: Maksymalna liczba klatek (wideo dłuższe są przycinane)
            feature_mode: 'raw' (132), 'bio' (65), 'hybrid' (197 = 65 bio + 132 raw)
        """
        self.features_list = features_list
        self.labels_list = labels_list
        self.max_frames = max_frames
        self.feature_mode = feature_mode

        # Automatyczne wykrywanie liczby cech z danych (elastyczność dla różnych trybów)
        if len(features_list) > 0:
            self.feature_dim = features_list[0].shape[1]

    def __len__(self):
        """Zwraca liczbę przykładów w datasecie"""
        return len(self.features_list)

    def __getitem__(self, idx):
        """
        Pobiera pojedynczy przykład z datasetu

        Returns:
            features: Tensor (max_frames, feature_dim) - sekwencja landmarks
            mask: Tensor (max_frames,) - maska pokazująca prawdziwe klatki (1) vs padding (0)
            label: Tensor (scalar) - label ćwiczenia (0-5)
        """
        features = self.features_list[idx]  # shape: (num_frames, feature_dim)
        label = self.labels_list[idx]  # liczba 0-5

        num_frames = features.shape[0]  # Rzeczywista liczba klatek w tym wideo

        # Normalizacja długości sekwencji do max_frames
        if num_frames > self.max_frames:
            # Wideo za długie - obcinamy końcowe klatki
            features = features[:self.max_frames]
        elif num_frames < self.max_frames:
            # Wideo za krótkie - dodajemy padding (zera) na końcu
            padding = np.zeros((self.max_frames - num_frames, self.feature_dim))
            features = np.concatenate([features, padding], axis=0)

        # Tworzenie maski attention - pokazuje modelowi które klatki są prawdziwe
        mask = np.ones(self.max_frames)  # Domyślnie wszystkie klatki są prawdziwe (1)
        if num_frames < self.max_frames:
            mask[num_frames:] = 0  # Zaznacza paddingowane klatki jako fałszywe (0)

        # Konwersja numpy arrays na PyTorch tensory
        return (
            torch.FloatTensor(features),  # (max_frames, feature_dim)
            torch.FloatTensor(mask),      # (max_frames,)
            torch.LongTensor([label])[0]  # scalar
        )


class ExerciseClassifier(nn.Module):
    """
    Model LSTM z mechanizmem attention do klasyfikacji ćwiczeń

    Architektura:
    1. Feature Extractor - gęste warstwy do wstępnej transformacji cech
    2. Bidirectional LSTM - przetwarzanie sekwencji w obu kierunkach
    3. Attention Mechanism - fokusowanie na ważnych klatkach wideo
    4. Classifier - ostateczna klasyfikacja do jednej z 6 klas ćwiczeń
    """
    def __init__(self, input_size=132, hidden_size=256, num_layers=2, num_classes=6, dropout=0.4):
        """
        Args:
            input_size: Liczba cech wejściowych (132 raw / 65 bio / 197 hybrid)
            hidden_size: Rozmiar ukrytego stanu LSTM (256)
            num_layers: Liczba warstw LSTM (2)
            num_classes: Liczba klas do klasyfikacji (6 ćwiczeń)
            dropout: Współczynnik dropout dla regularyzacji (0.4)
        """
        # wywolanie konstruktora klasy nn.Module
        super(ExerciseClassifier, self).__init__()

        self.hidden_size = hidden_size

        # === Feature Extractor ===
        # Transformuje surowe cechy w bardziej abstrakcyjną reprezentację
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, 256),  # Pierwsza warstwa gęsta
            nn.BatchNorm1d(256),         # Normalizacja batcha dla stabilności treningu
            nn.ReLU(),                   # Aktywacja nieliniowa
            nn.Dropout(dropout),         # Dropout zapobiega overfittingowi
            nn.Linear(256, 256),         # Druga warstwa gęsta
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # === Bidirectional LSTM ===
        # Przetwarza sekwencję klatek w obu kierunkach (forward i backward)
        self.lstm = nn.LSTM(
            input_size=256,              # Wejście z feature extractora
            hidden_size=hidden_size,     # 256 neuronów w każdym kierunku
            num_layers=num_layers,       # 2 warstwy LSTM
            batch_first=True,            # Format: (batch, seq, feature)
            dropout=dropout,             # Dropout między warstwami LSTM
            bidirectional=True           # Dwukierunkowy → output ma 512 wymiarów (256*2)
        )

        # === Attention Mechanism ===
        # Oblicza wagi attention dla każdej klatki (które klatki są ważne)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),  # 512 → 128 (bo bidirectional LSTM)
            nn.Tanh(),                         # Tanh pozwala na negatywne wagi attention
            nn.Linear(128, 1)                  # 128 → 1 (jedna waga attention per klatka)
        )

        # === Classifier ===
        # Finalna klasyfikacja na podstawie context vectora z attention
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),  # 512 → 256
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),              # 256 → 128
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)       # 128 → 6 (liczba klas ćwiczeń)
        )

    def forward(self, x, mask=None):
        """
        Forward pass przez model

        """
        batch_size, seq_len, feat_size = x.shape

        # BatchNorm1d wymaga 2D inputu, więc przekształcamy 
        x_reshaped = x.view(-1, feat_size)  # (liczba filmow * liczba klatek, liczba cech)
        features = self.feature_extractor(x_reshaped) 
        features = features.view(batch_size, seq_len, -1)  

        # LSTM przetwarza sekwencję w obu kierunkach (forward i backward)
        lstm_out, _ = self.lstm(features)  # ( , , 512)

        # Obliczamy wagi attention dla każdej klatki - które klatki są najważniejsze
        attention_weights = self.attention(lstm_out)  
        attention_weights = attention_weights.squeeze(-1)  

        # Maskowanie paddingu - paddingowane klatki dostają bardzo małą wagę (-1e9)
        # Po softmax stają się praktycznie zerem i nie wpływają na wynik
        if mask is not None:
            attention_weights = attention_weights.masked_fill(mask == 0, -1e9)

        # Softmax normalizuje wagi do sumy 1 - każda klatka ma swój udział w finalnej decyzji
        attention_weights = torch.softmax(attention_weights, dim=1)  

        # Batch Matrix Multiplication - ważona suma wszystkich klatek według wag attention
        # Wynik to "context vector" - podsumowanie całego wideo z naciskiem na ważne klatki
        context = torch.bmm(
            attention_weights.unsqueeze(1),  # (batch_size, 1, seq_len)
            lstm_out                          # (batch_size, seq_len, 512)
        ).squeeze(1)  # (batch_size, 512)

        # Ostateczna klasyfikacja context vectora do jednej z 6 klas ćwiczeń
        output = self.classifier(context)  # (batch_size, num_classes)

        return output


def load_dataset(dataset_file='landmarks_dataset_final.pkl', feature_mode='raw'):
    """
    Wczytuje dataset i konwertuje na odpowiednie cechy

    """
    mode_descriptions = {
        'raw': 'Raw Landmarks (132)',
        'bio': 'Biomechanical Features (65)',
        'hybrid': 'Hybrid Features (197 = 65 bio + 132 raw)'
    }

    print(f"Wczytywanie datasetu {dataset_file}")
    print(f"Tryb: {mode_descriptions.get(feature_mode, feature_mode)}")

    with open(dataset_file, 'rb') as f:
        dataset = pickle.load(f)

    print(f"Wczytano {len(dataset)} probek")

    features_list = []
    labels_list = []

    if feature_mode == 'bio':
        # Biomechanical features: ekstraktuje z raw landmarks
        print("Ekstrakcja cech biomechanicznych (65 cech per frame)")

        for sample_id, data in tqdm(dataset.items(), desc="Ekstrakcja cech"):
            landmarks = data['landmarks']
            
            bio_features = extract_biomechanical_features_sequence(landmarks)
            features_list.append(bio_features)
            labels_list.append(data['label'])

    elif feature_mode == 'hybrid':
        # Hybrid: bio (65) + raw (132) = 197 cech per frame
        print("Ekstrakcja hybrydowych cech (65 bio + 132 raw = 197 per frame)")
        
        for sample_id, data in tqdm(dataset.items(), desc="Ekstrakcja cech"):
            landmarks = data['landmarks']
            
            bio_features = extract_biomechanical_features_sequence(landmarks)
            
            raw_features = landmarks.reshape(landmarks.shape[0], -1)
            # polaczenie
            hybrid_features = np.concatenate([bio_features, raw_features], axis=1)
            features_list.append(hybrid_features)
            labels_list.append(data['label'])
    else:  # 'raw'
        
        for sample_id, data in dataset.items():
            landmarks = data['landmarks']
            
            landmarks_flat = landmarks.reshape(landmarks.shape[0], -1)
            features_list.append(landmarks_flat)
            labels_list.append(data['label'])

    print(f"Feature shape przykładowej próbki: {features_list[0].shape}")
    return features_list, labels_list


def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for landmarks, mask, labels in train_loader:
        landmarks, mask, labels = landmarks.to(device), mask.to(device), labels.to(device)

        optimizer.zero_grad()
        # predykcja
        outputs = model(landmarks, mask)

        loss = criterion(outputs, labels)

        # obliczanie gradientow
        loss.backward() 
        # ucinanie gradientow jak za duze
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        # aktualizacja wag
        optimizer.step()

        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        train_total += labels.size(0)
        # suma ile poprawnych predykcji
        train_correct += (predicted == labels).sum().item()
    # zwracamy sredni loss i accurecy
    return train_loss / len(train_loader), 100 * train_correct / train_total


def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for landmarks, mask, labels in val_loader:
            landmarks, mask, labels = landmarks.to(device), mask.to(device), labels.to(device)

            outputs = model(landmarks, mask)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    return val_loss / len(val_loader), 100 * val_correct / val_total


def train_model(model, train_loader, val_loader, num_epochs=100, learning_rate=0.0005, device='cuda', feature_mode='raw'):
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    # zmniejszanie learning rate gdy model przestaje sie poprawiac
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max', # sledzenie accurency ktora chcemy wymaksowac
        factor=0.5, # o ile zmniejszyc learning rate
        patience=3 # ile epok czekac 
    )

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_acc = 0.0
    epochs_without_improvement = 0
    early_stopping_patience = 15

    print(f"\nTrenowanie na: {device}")
    print(f"Epoki: {num_epochs}")
    print(f"Early stopping patience: {early_stopping_patience}\n")

    for epoch in range(num_epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            # Zapisz model z nazwą wskazującą tryb cech
            model_name = f'best_improved_classifier_{feature_mode}.pth'
            torch.save(model.state_dict(), model_name)
            print(f"  Zapisano najlepszy model: {model_name} (Val Acc: {val_acc:.2f}%)")
        else:
            epochs_without_improvement += 1
            print(f"  Brak poprawy ({epochs_without_improvement}/{early_stopping_patience})")

        if epochs_without_improvement >= early_stopping_patience:
            print(f"\nEarly stopping Brak poprawy przez {early_stopping_patience} epok.")
            print(f"Najlepsza Val Acc: {best_val_acc:.2f}%")
            break


    return train_losses, val_losses, train_accs, val_accs


def plot_training_history(train_losses, val_losses, train_accs, val_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(val_accs, label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('improved_training_history.png')
    print("\nZapisano wykres: improved_training_history.png")


def main():
    parser = argparse.ArgumentParser(description='Trenowanie modelu klasyfikacji ćwiczeń')
    parser.add_argument('--feature-mode', type=str, default='raw',
                       choices=['raw', 'bio', 'hybrid'],
                       help='Tryb cech: raw (132), bio (65), hybrid (197 = 65 bio + 132 raw)')
    args = parser.parse_args()

    FEATURE_MODE = args.feature_mode
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.0005
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("TRENOWANIE MODELU LSTM - KLASYFIKACJA ĆWICZEŃ")

    mode_descriptions = {
        'raw': 'Raw Landmarks (132)',
        'bio': 'Biomechanical Features (65)',
        'hybrid': 'Hybrid Features (197 = 65 bio + 132 raw)'
    }

    print(f"\nParametry:")
    print(f"  Tryb: {mode_descriptions[FEATURE_MODE]}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Device: {DEVICE}")

    
    # Wszystkie tryby (raw, bio, hybrid) uzywaja tego samego datasetu
    if os.path.exists('data\processed\landmarks_dataset_final.pkl'):
        dataset_file = 'data\processed\landmarks_dataset_final.pkl'

    features_list, labels_str = load_dataset(dataset_file, feature_mode=FEATURE_MODE)

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(labels_str)

    print(f"\nKlasy ({len(label_encoder.classes_)}):")
    for i, cls in enumerate(label_encoder.classes_):
        count = sum(1 for l in labels if l == i)
        print(f"  {i:2d}: {cls:30s} ({count:4d} próbek)")

    # zapisanie label encoder
    encoder_filename = f'improved_label_encoder_{FEATURE_MODE}.pkl'
    with open(encoder_filename, 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"\nZapisano label encoder: {encoder_filename}")

    X_train, X_val, y_train, y_val = train_test_split(
        features_list, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"\nRozmiar datasetu:")
    print(f"  Train: {len(X_train)} próbek")
    print(f"  Val:   {len(X_val)} próbek")

    # ustawienie input size
    input_size = features_list[0].shape[1]
    expected_sizes = {'raw': 132, 'bio': 65, 'hybrid': 197}
    print(f"\n[OK] Input size: {input_size}")
    print(f"   Expected: {expected_sizes[FEATURE_MODE]}")

    train_dataset = ExerciseDataset(X_train, y_train, max_frames=300, feature_mode=FEATURE_MODE)
    val_dataset = ExerciseDataset(X_val, y_val, max_frames=300, feature_mode=FEATURE_MODE)

    # drop_last=True aby uniknąć błędu BatchNorm z batch_size=1
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ExerciseClassifier(
        input_size=input_size,
        hidden_size=256,
        num_layers=2,
        num_classes=len(label_encoder.classes_),
        dropout=0.4
    ).to(DEVICE)

    print(f"\nModel:")
    print(f"Liczba parametrow: {sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=DEVICE,
        feature_mode=FEATURE_MODE
    )

    plot_training_history(train_losses, val_losses, train_accs, val_accs)

    print("TRENOWANIE ZAKONCZONE")
    print(f"\nNajlepsza Val Accuracy: {max(val_accs):.2f}%")

if __name__ == '__main__':
    main()
