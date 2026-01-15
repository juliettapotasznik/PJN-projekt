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

import json
import time
import sys
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from tqdm import tqdm

# Import z lstm/ollama_feedback.py
sys.path.insert(0, str(Path(__file__).parent.parent / 'lstm'))
from ollama_feedback import generate_feedback_with_ollama


# ============================================================================
# GENEROWANIE FEEDBACKU
# ============================================================================

def generate_ollama_feedback(
    form_analysis: Dict[str, Any],
    exercise_name: str,
    model_name: str = "llama3",
    api_url: str = "http://localhost:11434"
) -> Dict[str, Any]:
    """Generuje feedback używając Ollama API"""

    start_time = time.time()

    feedback_text = generate_feedback_with_ollama(
        form_analysis,
        exercise_name,
        model=model_name,
        ollama_url=api_url
    )

    generation_time = time.time() - start_time

    if feedback_text:
        return {
            'feedback': feedback_text,
            'model': f"ollama/{model_name}",
            'generation_time': generation_time,
            'metadata': {}
        }
    else:
        return {
            'feedback': None,
            'model': f"ollama/{model_name}",
            'generation_time': generation_time,
            'error': 'Ollama unavailable or generation failed'
        }


def generate_feedback(
    form_analysis: Dict[str, Any],
    exercise_name: str,
    model_type: str = "ollama",
    **kwargs
) -> Dict[str, Any]:
    """Główna funkcja generująca feedback"""

    if model_type == "ollama":
        return generate_ollama_feedback(
            form_analysis,
            exercise_name,
            model_name=kwargs.get('model_name', 'llama3'),
            api_url=kwargs.get('api_url', 'http://localhost:11434')
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def load_dataset(dataset_path: str) -> List[Dict[str, Any]]:
    """Wczytuje dataset z analizami formy"""

    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    # Pomocnicza funkcja sprawdzająca czy przykład jest prawidłowy
    def is_valid(d):
        return (
            'error' not in d
            and isinstance(d.get('analysis'), dict)
            and 'issues' in d.get('analysis', {})
            and 'exercise' in d
        )

    successful = [d for d in dataset if is_valid(d)]

    print(f"Wczytano dataset: {len(dataset)} przykładów")
    print(f"  - Udane analizy: {len(successful)}")
    print(f"  - Błędy/niepełne: {len(dataset) - len(successful)}")

    return successful


def calculate_relevance(feedback: str, issues: List[Dict[str, Any]]) -> float:
    """
    Sprawdza czy feedback odnosi się do problemów wykrytych w analizie

    Returns:
        Score 0-1 (odsetek issues wspomnianych w feedbacku)
    """
    if not issues:
        return 1.0

    feedback_lower = feedback.lower()

    # słowa kluczowe z issues
    keywords = []
    for issue in issues:
        msg = issue.get('message', '').lower()
        # wyciaganie kluczowych słow (nazwy stawów)
        for word in ['kolano', 'knee', 'biodro', 'hip', 'bark', 'shoulder', 'łokieć', 'elbow', 'plecy', 'back']:
            if word in msg:
                keywords.append(word)

    if not keywords:
        return 1.0

    # sprawdzanie ile keywords jest w feedbacku
    mentioned = sum(1 for kw in keywords if kw in feedback_lower)

    return mentioned / len(keywords)


def calculate_positivity(feedback: str) -> float:
    """
    Sprawdza czy feedback jest pozytywny/motywujący

    Returns:
        Score 0-1 (odsetek pozytywnych słów)
    """
    feedback_lower = feedback.lower()

    positive_words = [
        'świetna', 'dobra', 'super', 'excellent', 'great', 'good',
        'tak trzymaj', 'brawo', 'postępy', 'popraw', 'lepiej'
    ]

    negative_words = [
        'źle', 'badly', 'terrible', 'awful', 'kiepsko', 'słabo'
    ]

    # zliczanie pozytywnych 
    positive_count = sum(1 for word in positive_words if word in feedback_lower)
    # zliczanie negatywnych 
    negative_count = sum(1 for word in negative_words if word in feedback_lower)

    total = positive_count + negative_count

    if total == 0:
        return 0.5  # neutral

    return positive_count / total


def evaluate_model(
    model_type: str,
    dataset: List[Dict[str, Any]],
    display_name: str,
    **model_kwargs
) -> Dict[str, Any]:
    """
    Ewaluuje pojedynczy model na datasecie (metryki bezreferencyjne)

    """

    print(f"EWALUACJA: {display_name}")

    results = {
        'model_name': display_name,
        'feedbacks': [],
        'metrics': {
            'generation_time': [],
            'feedback_length': [],
            'relevance': [],
            'positivity': []
        },
        'errors': 0
    }

    for i, example in enumerate(tqdm(dataset, desc=f"Ewaluacja {display_name}")):
        try:
            # przygotowywanie inputu
            form_analysis = example.get('analysis')
            exercise_name = example.get('exercise')

            # Debug: sprawdzanie czy dane są prawidłowe
            if form_analysis is None:
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: analysis is None. Keys: {list(example.keys())}")
                continue

            if not isinstance(form_analysis, dict):
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: analysis is not dict, it's {type(form_analysis)}")
                continue

            issues = form_analysis.get('issues', [])

            # generowanie feedbacku
            start_time = time.time()
            result = generate_feedback(
                form_analysis,
                exercise_name,
                model_type=model_type,
                **model_kwargs
            )
            generation_time = time.time() - start_time

            if 'error' in result or result['feedback'] is None:
                results['errors'] += 1
                print(f"\n  [ERROR] Example {i}: {result.get('error', 'No feedback generated')}")
                continue

            hypothesis_feedback = result['feedback']

            # Oblicz metryki bezreferencyjne
            relevance = calculate_relevance(hypothesis_feedback, issues)
            positivity = calculate_positivity(hypothesis_feedback)

            # Zapisz wyniki
            results['feedbacks'].append({
                'video': example.get('video_name', f'example_{i}'),
                'exercise': exercise_name,
                'feedback': hypothesis_feedback,
                'generation_time': generation_time,
                'feedback_length': len(hypothesis_feedback),
                'relevance': relevance,
                'positivity': positivity
            })

            results['metrics']['generation_time'].append(generation_time)
            results['metrics']['feedback_length'].append(len(hypothesis_feedback))
            results['metrics']['relevance'].append(relevance)
            results['metrics']['positivity'].append(positivity)

        except Exception as e:
            results['errors'] += 1
            import traceback
            print(f"\n  [ERROR] Example {i}: {e}")
            print(f"  Traceback: {traceback.format_exc()}")

    # Obliczanie średnie
    results['avg_metrics'] = {}
    for metric_name, values in results['metrics'].items():
        if values:
            results['avg_metrics'][metric_name] = float(np.mean(values))
            results['avg_metrics'][f'{metric_name}_std'] = float(np.std(values))
        else:
            results['avg_metrics'][metric_name] = 0.0
            results['avg_metrics'][f'{metric_name}_std'] = 0.0

    # Podsumowanie
    print(f"PODSUMOWANIE: {display_name}")
    print(f"Przetworzono: {len(results['feedbacks'])}/{len(dataset)} przykładów")
    print(f"Błędy: {results['errors']}")
    print(f"\nŚrednie metryki:")
    print(f"  Relevance:  {results['avg_metrics']['relevance']:.3f} ± {results['avg_metrics']['relevance_std']:.3f}")
    print(f"  Positivity: {results['avg_metrics']['positivity']:.3f} ± {results['avg_metrics']['positivity_std']:.3f}")
    print(f"  Czas gen.:  {results['avg_metrics']['generation_time']:.3f}s ± {results['avg_metrics']['generation_time_std']:.3f}s")
    print(f"  Długość:    {results['avg_metrics']['feedback_length']:.0f} ± {results['avg_metrics']['feedback_length_std']:.0f} znaków")

    return results


def compare_models(results_list: List[Dict[str, Any]]) -> None:
    """Porównywanie wyników wszystkich modeli"""

    print("PORÓWNANIE MODELI")

    # Tabela porównawcza
    print(f"{'Model':<25} {'Relevance':<12} {'Positivity':<12} {'Czas (s)':<12} {'Długość':<10}")
    print("-" * 80)

    for result in results_list:
        name = result['model_name']
        metrics = result['avg_metrics']

        print(f"{name:<25} "
              f"{metrics['relevance']:<12.3f} "
              f"{metrics['positivity']:<12.3f} "
              f"{metrics['generation_time']:<12.3f} "
              f"{metrics['feedback_length']:<10.0f}")

    print()


    print("Najlepszy model dla każdej metryki:")

    best_relevance = max(results_list, key=lambda r: r['avg_metrics']['relevance'])
    print(f"  {'RELEVANCE':<12}: {best_relevance['model_name']} ({best_relevance['avg_metrics']['relevance']:.3f})")

    best_positivity = max(results_list, key=lambda r: r['avg_metrics']['positivity'])
    print(f"  {'POSITIVITY':<12}: {best_positivity['model_name']} ({best_positivity['avg_metrics']['positivity']:.3f})")

    # Najszybszy model
    fastest_result = min(results_list, key=lambda r: r['avg_metrics']['generation_time'])
    print(f"  {'NAJSZYBSZY':<12}: {fastest_result['model_name']} ({fastest_result['avg_metrics']['generation_time']:.3f}s)")


def main():
    """Główna funkcja"""

    print("EWALUACJA MODELI NLP - GENEROWANIE FEEDBACKU TRENINGOWEGO")

    # 1. wczytywanie datasetu
    dataset_path = Path(__file__).parent / 'nlp_dataset.json'
    dataset = load_dataset(str(dataset_path))

    if len(dataset) == 0:
        print("BŁĄD: Pusty dataset!")
        return

    print(f"\nDataset zawiera {len(dataset)} przykładów")

    # 2. przygotowywanie modeli do ewaluacji
    models_to_evaluate = [
        {
            'name': 'Ollama llama3',
            'type': 'ollama',
            'kwargs': {'model_name': 'llama3'}
        },
        {
            'name': 'Ollama mistral',
            'type': 'ollama',
            'kwargs': {'model_name': 'mistral'}
        },
        {
            'name': 'Ollama gemma2',
            'type': 'ollama',
            'kwargs': {'model_name': 'gemma2'}
        },

    ]

    print(f"\nModele do ewaluacji: {len(models_to_evaluate)}")
    for model in models_to_evaluate:
        print(f"  - {model['name']}")

    # 3. Ewaluuje każdy model
    all_results = []

    for model_config in models_to_evaluate:
        result = evaluate_model(
            model_config['type'],
            dataset,
            model_config['name'],
            **model_config['kwargs']
        )
        all_results.append(result)

    # 4. porownywanie modeli
    compare_models(all_results)

    # 5. zapisywanie wynikó do pliku
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / 'evaluation_results.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nWyniki zapisane do: {output_file}")

if __name__ == '__main__':
    main()
