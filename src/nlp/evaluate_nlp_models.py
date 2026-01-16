"""
Pipeline ewaluacji modeli NLP generujących feedback treningowy

Porównuje różne modele Ollama:
- llama3 (Meta)
- mistral (Mistral AI)
- gemma2 (Google)

Metryki (bezreferencyjne):
- Relevance: Czy feedback odnosi się do wykrytych problemów
- Positivity: Czy feedback jest pozytywny/motywujący
- Czas generacji
- Długość feedbacku
"""

# Importy bibliotek standardowych
import json  # Do obsługi plików JSON z wynikami
import time  # Do mierzenia czasu generacji feedbacku
import sys   # Do modyfikacji ścieżek importu
from pathlib import Path  # Do operacji na ścieżkach plików
import numpy as np  # Do obliczeń statystycznych (średnie, odchylenia)
from tqdm import tqdm  # Paski postępu w konsoli

# Import generatora feedbacku z modułu LSTM
# Dodajemy ścieżkę do sys.path, żeby móc zaimportować z innego folderu
sys.path.insert(0, str(Path(__file__).parent.parent / 'lstm'))
from ollama_feedback import generate_feedback_with_ollama


def generate_ollama_feedback(
    form_analysis,
    exercise_name,
    model_name="llama3",
    api_url="http://localhost:11434"
):
    """
    Generuje feedback używając Ollama API i mierzy czas generacji

    """

    # zapisanie czasu rozpoczęcia dla mierzenia wydajności
    start_time = time.time()

    # wywolanie funkcję generującej feedback z ollama_feedback.py
    feedback_text = generate_feedback_with_ollama(
        form_analysis,
        exercise_name,
        model=model_name,
        ollama_url=api_url
    )

    # obliczanie ile czasu zajęła generacja
    generation_time = time.time() - start_time

    # sprawdzanie czy generacja się powiodła
    if feedback_text:
        # Sukces - zwracane feedback z metrykami
        return {
            'feedback': feedback_text,
            'model': f"ollama/{model_name}",
            'generation_time': generation_time,
            'metadata': {}
        }
    else:
        # Błąd - zwracanie informację o niepowodzeniu
        return {
            'feedback': None,
            'model': f"ollama/{model_name}",
            'generation_time': generation_time,
            'error': 'Ollama unavailable or generation failed'
        }


def generate_feedback(
    form_analysis,
    exercise_name,
    model_type="ollama",
    **kwargs
):
    """
    Główna funkcja generująca feedback 

    """

    if model_type == "ollama":
        # pobieranie nazwę modelu i URL z kwargs
        return generate_ollama_feedback(
            form_analysis,
            exercise_name,
            model_name=kwargs.get('model_name', 'llama3'),  # Domyślnie llama3
            api_url=kwargs.get('api_url', 'http://localhost:11434')  # Domyślnie localhost
        )
    else:
        # Nieobsługiwany typ modelu
        raise ValueError(f"Unknown model_type: {model_type}")


def load_dataset(dataset_path):
    """
    Wczytuje dataset z analizami formy i filtruje nieprawidłowe przykłady

    Dataset powinien zawierać analizy wideo z ćwiczeń, gdzie dla każdego:
    - Jest analiza formy (kąty stawów, pozycje, symetria)
    - Są wykryte problemy (issues)
    - Jest nazwa ćwiczenia

    """

    # Wczytywanie pliku JSON
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    # Pomocnicza funkcja sprawdzająca czy przykład jest prawidłowy
    def is_valid(d):
        """Sprawdza czy przykład ma wszystkie wymagane pola"""
        return (
            'error' not in d  # Nie ma błędów w analizie
            and isinstance(d.get('analysis'), dict)  # Analiza to słownik
            and 'issues' in d.get('analysis', {})  # Są wykryte problemy
            and 'exercise' in d  # Jest nazwa ćwiczenia
        )

    # filtruje tylko prawidłowe przykłady
    successful = [d for d in dataset if is_valid(d)]

    # pokazanie statystyki wczytanych danych
    print(f"Wczytano dataset: {len(dataset)} przykładów")
    print(f"  - Udane analizy: {len(successful)}")
    print(f"  - Błędy/niepełne: {len(dataset) - len(successful)}")

    return successful


def calculate_relevance(feedback, issues):
    """
    Metryka RELEVANCE: Sprawdza czy feedback odnosi się do problemów wykrytych w analizie

    Dobry feedback powinien wspominać konkretne problemy znalezione w analizie formy.
    Ta metryka sprawdza, czy kluczowe słowa z wykrytych problemów (nazwy stawów,
    części ciała) pojawiają się w wygenerowanym feedbacku.

    Returns:
        Score 0-1 (odsetek issues wspomnianych w feedbacku)
        1.0 = wszystkie problemy wspomniane
        0.0 = żaden problem nie wspomniany
    """
    # Jeśli nie ma problemów odrazu dajemy 1
    if not issues:
        return 1.0

    # konwertuje na małe litery dla porównania
    feedback_lower = feedback.lower()

    # wyciaganie słowa kluczowego z wykrytych problemów
    keywords = []
    for issue in issues:
        msg = issue.get('message', '').lower()
        # szukanie nazw części ciała i terminów w wiadomości o problemie
        body_parts = [
            # Stawy
            'kolano', 'knee',
            'biodro', 'hip',
            'bark', 'shoulder', 'ramię', 'ramion',
            'łokieć', 'elbow',
            'plecy', 'back',
            'tułów', 'torso',
            # Inne części ciała
            'ręka', 'dłoń', 'hand',
            'noga', 'nog', 'leg',
            'kostka', 'ankle',
            # Terminy analizy
            'asymetria', 'asymmetry',
            'szerokość', 'width',
            'wysokość', 'height',
            'rozstaw', 'stance'
        ]
        for word in body_parts:
            if word in msg:
                keywords.append(word)

    # Jeśli nie znaleziono żadnych słów kluczowych, daje 1
    if not keywords:
        return 1.0

    # Policz ile słów kluczowych zostało wspomnianych w feedbacku
    mentioned = sum(1 for kw in keywords if kw in feedback_lower)

    # Zwróć proporcję wspomnianych problemów
    return mentioned / len(keywords)


def calculate_positivity(feedback):
    """
    Metryka POSITIVITY: Sprawdza czy feedback jest pozytywny/motywujący

    Dobry feedback treningowy powinien być konstruktywny i motywujący, a nie
    demotywujący. Ta metryka analizuje balans między pozytywnymi a negatywnymi
    słowami w tekście.

    Returns:
        Score 0-1 (odsetek pozytywnych słów)
        1.0 = tylko pozytywne słowa (bardzo motywujący)
        0.5 = neutralny (brak pozytywnych i negatywnych słów)
        0.0 = tylko negatywne słowa (demotywujący)
    """
    # Konwertuj na małe litery
    feedback_lower = feedback.lower()

    # Lista pozytywnych/motywujących słów (po polsku i angielsku)
    positive_words = [
        # Podstawowe pozytywne
        'świetna', 'świetnie', 'świetny', 'dobra', 'dobrze', 'dobry', 'super', 'excellent', 'great', 'good',
        # Motywacja i pochwały
        'tak trzymaj', 'brawo', 'gratulacje', 'wspaniale', 'doskonale', 'perfekcyjnie', 'perfect', 'awesome', 'amazing',
        # Postęp i poprawa
        'postępy', 'postęp', 'popraw', 'poprawa', 'lepiej', 'lepszy', 'better', 'improved', 'improvement', 'progress',
        # Zachęta
        'udało się', 'sukces', 'success', 'well done', 'keep going', 'kontynuuj', 'dalej', 'mocna', 'mocne',
        # Pozytywna ocena
        'prawidłowo', 'prawidłowa', 'correct', 'właściwie', 'properly', 'zbliżone', 'blisko',
        'dostatecznie', 'wystarczająco', 'enough', 'adequate', 'solidnie', 'solid'
    ]

    # Lista negatywnych/demotywujących słów
    negative_words = [
        # Podstawowe negatywne
        'źle', 'zła', 'zły', 'badly', 'bad', 'terrible', 'awful', 'kiepsko', 'słabo', 'słaba', 'słaby',
        # Ostrzeżenia i błędy
        'błąd', 'błędnie', 'error', 'wrong', 'incorrect', 'nieprawidłowo', 'nieprawidłowa', 'nieprawidłowy',
        # Porażka
        'niepowodzenie', 'failure', 'fail', 'nieudane', 'fatalnie', 'fatalny', 'fatalna',
        # Negatywna ocena
        'beznadziejnie', 'beznadziejny', 'hopeless', 'poor', 'horrible', 'very bad', 'very poor'
    ]

    # liczenie wystąpienia pozytywnych słów(jesli istnieje dodaje wartosc 1)
    positive_count = sum(1 for word in positive_words if word in feedback_lower)

    # liczenie wystąpienia negatywnych słów
    negative_count = sum(1 for word in negative_words if word in feedback_lower)

    # Suma wszystkich emocjonalnych słów
    total = positive_count + negative_count

    # Jeśli nie ma ani pozytywnych ani negatywnych słów, uznaj za neutralny
    if total == 0:
        return 0.5  # neutral

    # Zwróć proporcję pozytywnych słów
    return positive_count / total


def evaluate_model(
    model_type,
    dataset,
    display_name,
    **model_kwargs
):
    """
    Ewaluuje pojedynczy model NLP na całym datasecie

    Proces ewaluacji:
    1. Dla każdego przykładu w datasecie generuje feedback
    2. Oblicza metryki jakości (relevance, positivity)
    3. Mierzy wydajność (czas generacji, długość tekstu)
    4. Agreguje wyniki i oblicza średnie

    Używamy metryk bezreferencyjnych (nie potrzebujemy "złotych" przykładów),
    bo oceniamy jakość feedbacku na podstawie analizy formy.

    """

    print(f"EWALUACJA: {display_name}")

    # Struktura przechowująca wyniki ewaluacji
    results = {
        'model_name': display_name,
        'feedbacks': [],  # Lista wszystkich wygenerowanych feedbacków
        'metrics': {      # Metryki dla każdego przykładu
            'generation_time': [],   # Czas generacji w sekundach
            'feedback_length': [],   # Długość tekstu w znakach
            'relevance': [],         # Score 0-1: czy odnosi się do problemów
            'positivity': []         # Score 0-1: czy jest motywujący
        },
        'errors': 0  # Licznik nieudanych generacji
    }

    # Iteruj przez wszystkie przykłady w datasecie
    for i, example in enumerate(tqdm(dataset, desc=f"Ewaluacja {display_name}")):
        try:
            #Przygotowanie danych wejściowych 
            form_analysis = example.get('analysis')
            exercise_name = example.get('exercise')

            # Walidacja danych czy analiza jest poprawna
            if form_analysis is None:
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: analysis is None. Keys: {list(example.keys())}")
                continue

            if not isinstance(form_analysis, dict):
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: analysis is not dict, it's {type(form_analysis)}")
                continue

            # wyciaganie listy problemów z analizy
            issues = form_analysis.get('issues', [])

            # Generowanie feedbacku 
            start_time = time.time()
            result = generate_feedback(
                form_analysis,
                exercise_name,
                model_type=model_type,
                **model_kwargs # rozpakowanie słownika na nazwane argumenty
            )
            generation_time = time.time() - start_time

            # sprawdzanie czy generacja się powiodła
            if 'error' in result or result['feedback'] is None:
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: {result.get('error', 'No feedback generated')}")
                continue

            hypothesis_feedback = result['feedback']

            # Obliczanie metryk jakości 
            # Relevance: Czy feedback odnosi się do wykrytych problemów?
            relevance = calculate_relevance(hypothesis_feedback, issues)

            # Positivity: Czy feedback jest motywujący/pozytywny?
            positivity = calculate_positivity(hypothesis_feedback)

            # Zapisywanie wyników 
            results['feedbacks'].append({
                'video': example.get('video_name', f'example_{i}'),
                'exercise': exercise_name,
                'feedback': hypothesis_feedback,
                'generation_time': generation_time,
                'feedback_length': len(hypothesis_feedback),
                'relevance': relevance,
                'positivity': positivity
            })

            # dodanie metryk do list 
            results['metrics']['generation_time'].append(generation_time)
            results['metrics']['feedback_length'].append(len(hypothesis_feedback))
            results['metrics']['relevance'].append(relevance)
            results['metrics']['positivity'].append(positivity)

        except Exception as e:
            # Obsługa nieoczekiwanych błędów
            results['errors'] += 1
            import traceback
            print(f"\n  [ERROR] Example {i}: {e}")
            print(f"  Traceback: {traceback.format_exc()}")

    # Obliczanie średnich i odchyleń standardowych 
    results['avg_metrics'] = {}
    for metric_name, values in results['metrics'].items():
        if values:  # Jeśli są jakieś wartości
            # Średnia arytmetyczna
            results['avg_metrics'][metric_name] = float(np.mean(values))
            # Odchylenie standardowe (rozrzut wartości)
            results['avg_metrics'][f'{metric_name}_std'] = float(np.std(values))
        else:  # Brak wartości (wszystkie próby się nie powiodły)
            results['avg_metrics'][metric_name] = 0.0
            results['avg_metrics'][f'{metric_name}_std'] = 0.0

    # Wyświetlanie podsumowania w konsoli 
    print(f"\n{'='*60}")
    print(f"PODSUMOWANIE: {display_name}")
    print(f"{'='*60}")
    print(f"Przetworzono: {len(results['feedbacks'])}/{len(dataset)} przykładów")
    print(f"Błędy: {results['errors']}")
    print(f"\nŚrednie metryki:")
    print(f"  Relevance:  {results['avg_metrics']['relevance']:.3f} ± {results['avg_metrics']['relevance_std']:.3f}")
    print(f"  Positivity: {results['avg_metrics']['positivity']:.3f} ± {results['avg_metrics']['positivity_std']:.3f}")
    print(f"  Czas gen.:  {results['avg_metrics']['generation_time']:.3f}s ± {results['avg_metrics']['generation_time_std']:.3f}s")
    print(f"  Długość:    {results['avg_metrics']['feedback_length']:.0f} ± {results['avg_metrics']['feedback_length_std']:.0f} znaków")
    print(f"{'='*60}\n")

    return results


def compare_models(results_list):
    """
    Porównuje wyniki wszystkich ewaluowanych modeli i wyświetla tabelę porównawczą

    Pokazuje side-by-side porównanie wszystkich metryk dla każdego modelu,
    oraz wskazuje najlepszy model w każdej kategorii.
    """
    print("PORÓWNANIE MODELI")

    # Tabela porównawcza wszystkich modeli 
    # Nagłówek tabeli z wyrównanymi kolumnami
    print(f"{'Model':<25} {'Relevance':<12} {'Positivity':<12} {'Czas (s)':<12} {'Długość':<10}")
    print("-" * 80)

    # Wiersz dla każdego modelu
    for result in results_list:
        name = result['model_name']
        metrics = result['avg_metrics']

        # Wyświetlanie wszystkich metryk w jednej linii
        print(f"{name:<25} "                           # Nazwa modelu (wyrównana do lewej)
              f"{metrics['relevance']:<12.3f} "         # Relevance score
              f"{metrics['positivity']:<12.3f} "        # Positivity score
              f"{metrics['generation_time']:<12.3f} "   # Czas w sekundach
              f"{metrics['feedback_length']:<10.0f}")   # Długość w znakach

    print()

    # najlepsze modele w każdej kategorii 
    print("Najlepszy model dla każdej metryki:")
    print()

    # Najwyższy Relevance score (najbardziej trafny feedback)
    best_relevance = max(results_list, key=lambda r: r['avg_metrics']['relevance'])
    print(f"  {'RELEVANCE':<12}: {best_relevance['model_name']} ({best_relevance['avg_metrics']['relevance']:.3f})")

    # Najwyższy Positivity score (najbardziej motywujący)
    best_positivity = max(results_list, key=lambda r: r['avg_metrics']['positivity'])
    print(f"  {'POSITIVITY':<12}: {best_positivity['model_name']} ({best_positivity['avg_metrics']['positivity']:.3f})")

    # Najszybszy model (najmniejszy czas generacji)
    fastest_result = min(results_list, key=lambda r: r['avg_metrics']['generation_time'])
    print(f"  {'NAJSZYBSZY':<12}: {fastest_result['model_name']} ({fastest_result['avg_metrics']['generation_time']:.3f}s)")

    print("="*80 + "\n")


def main():
    """
    Główna funkcja uruchamiająca pipeline ewaluacji modeli NLP

    Pipeline składa się z 5 kroków:
    1. Wczytanie datasetu z analizami formy
    2. Konfiguracja modeli do porównania
    3. Ewaluacja każdego modelu na datasecie
    4. Porównanie wyników wszystkich modeli
    5. Zapisanie wyników do pliku JSON
    """

    print("EWALUACJA MODELI NLP - GENEROWANIE FEEDBACKU TRENINGOWEGO")

    #  Wczytanie datasetu 
    dataset_path = Path(__file__).parent / 'nlp_dataset.json'
    dataset = load_dataset(str(dataset_path))

    # saprawdzanie czy dataset nie jest pusty
    if len(dataset) == 0:
        print("BŁĄD: Pusty dataset! Upewnij się, że nlp_dataset.json istnieje i zawiera dane.")
        return

    print(f"\nDataset zawiera {len(dataset)} przykładów do ewaluacji")

    # Konfiguracja modeli do porównania 
    # Lista modeli Ollama do przetestowania
    models_to_evaluate = [
        {
            'name': 'Ollama llama3',      # Meta's Llama 3
            'type': 'ollama',
            'kwargs': {'model_name': 'llama3'}
        },
        {
            'name': 'Ollama mistral',     # Mistral AI
            'type': 'ollama',
            'kwargs': {'model_name': 'mistral'}
        },
        {
            'name': 'Ollama gemma2',      # Google's Gemma 2
            'type': 'ollama',
            'kwargs': {'model_name': 'gemma2'}
        },
    ]

    print(f"\nModele do ewaluacji: {len(models_to_evaluate)}")
    for model in models_to_evaluate:
        print(f"  - {model['name']}")
    print()

    #  Ewaluacja każdego modelu 
    all_results = []

    for model_config in models_to_evaluate:
        # Ewaluujw model i zbiera wyniki
        result = evaluate_model(
            model_config['type'],
            dataset,
            model_config['name'],
            **model_config['kwargs']
        )
        all_results.append(result)

    #   Porównanie modeli 
    compare_models(all_results)

    #  Zapisanie wyników do pliku
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)  # Utwórz folder jeśli nie istnieje

    output_file = output_dir / 'evaluation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"Wyniki zapisane do: {output_file}")
    print("\nEwaluacja zakończona pomyślnie!")

if __name__ == '__main__':
    main()
