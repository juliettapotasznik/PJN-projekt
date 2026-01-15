"""
Generuje naturalny feedback używając Ollama LLM
"""

import json
import requests
from pathlib import Path


def load_exercise_guides():
    """
    Wczytuje definicje prawidłowej formy dla każdego ćwiczenia
    """
    guides_file = 'exercise_form_guides.json'

    if Path(guides_file).exists():
        with open(guides_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    # Jeśli plik nie istnieje, zwróć pusty dict
    return {}


def create_ollama_prompt(analysis, exercise_name):
    """
    Tworzy prompt dla Ollama na podstawie analizy numerycznej
    """

    guides = load_exercise_guides()
    exercise_guide = guides.get(exercise_name, {})

    # przygotowanie informacji o prawidłowej formie
    ideal_form_text = ""
    if 'ideal_form' in exercise_guide:
        ideal_form_text = "PRAWIDŁOWA FORMA:\n"
        for key, value in exercise_guide['ideal_form'].items():
            ideal_form_text += f"- {key}: {value}\n"

    # Przygotuj wykryte problemy
    high_issues = [i for i in analysis['issues'] if i['severity'] == 'high']
    medium_issues = [i for i in analysis['issues'] if i['severity'] == 'medium']

    issues_text = ""
    if high_issues or medium_issues:
        issues_text = "WYKRYTE PROBLEMY:\n"
        if high_issues:
            issues_text += "WAZNE:\n"
            for issue in high_issues[:3]:  # Max 3 najważniejsze
                issues_text += f"- {issue['message']}\n"
        if medium_issues and len(high_issues) < 3:
            issues_text += "SREDNIE:\n"
            for issue in medium_issues[:2]:  # Max 2 średnie
                issues_text += f"- {issue['message']}\n"

    # Informacja o mocnych stronach (symetria)
    strengths_text = ""
    sym_analysis = analysis.get('symmetry_analysis', {})
    good_symmetry = [name for name, data in sym_analysis.items() if data['user_mean_diff'] < 15]
    if good_symmetry:
        strengths_text = f"MOCNE STRONY:\n- Dobra symetria: {len(good_symmetry)}/4 aspektów\n"

    # Prompt dla Ollama
    prompt = f"""Jesteś trenerem personalnym analizującym formę wykonania ćwiczenia.

ĆWICZENIE: {exercise_name}

{ideal_form_text}

ANALIZA UŻYTKOWNIKA:
- Ogólna ocena: {analysis['overall_score']:.1f}/100 punktów

{strengths_text}

{issues_text}

ZADANIE:
Wygeneruj zwięzły feedback (3-5 zdań) w języku polskim:
1. Jeśli score >70: Zacznij od pochwały za to co jest dobre
2. Wskaż 1-2 najważniejsze rzeczy do poprawy (priorytetyzuj problemy WAZNE)
3. Daj konkretną, praktyczną sugestię JAK to poprawić (nie tylko CO jest źle)
4. Użyj przyjaznego, motywującego tonu - jesteś trenerem, nie krytykiem
5. Jeśli score <50: Zasugeruj ćwiczenie z lżejszym ciężarem lub asystą

WAŻNE:
- Nie używaj list numerowanych ani punktowanych
- Pisz w stylu naturalnej rozmowy z trenerem
- Używaj konkretnych wskazówek, nie ogólników
- Nie powtarzaj dokładnych wartości kątów - tłumacz je prosto
- Maksymalnie 5 zdań

PRZYKŁAD DOBREGO FEEDBACKU:
"Świetna stabilność i symetria! Obie nogi pracują równomiernie. Spróbuj jednak zejść trochę niżej w przysiadzie - wyobraź sobie że siadasz na niskim krześle. To pomoże Ci osiągnąć lepszy zakres ruchu i bardziej zaangażować mięśnie nóg."

Twój feedback:"""

    return prompt


def generate_feedback_with_ollama(analysis, exercise_name, model='llama3', ollama_url='http://localhost:11434'):
    """
    Generuje naturalny feedback używając Ollama

    """

    # Sprawdź czy Ollama jest dostępna
    try:
        health_check = requests.get(f"{ollama_url}/api/tags", timeout=2)
        if health_check.status_code != 200:
            return None
    except:
        return None

    # Stwórz prompt
    prompt = create_ollama_prompt(analysis, exercise_name)

    # Wywołaj Ollama API
    try:
        response = requests.post(
            f'{ollama_url}/api/generate',
            json={
                'model': model,
                'prompt': prompt,
                'stream': False,
                'options': {
                    'temperature': 0.7,
                    'top_p': 0.9,
                    'num_predict': 256  # Max długość odpowiedzi
                }
            },
            timeout=120  # 2 minuty - zwiększone dla pierwszego uruchomienia
        )

        if response.status_code == 200:
            result = response.json()
            feedback = result.get('response', '').strip()

            # Usuń ewentualne "Twój feedback:" jeśli model je powtórzył
            if feedback.startswith('Twój feedback:'):
                feedback = feedback[14:].strip()

            return feedback
        else:
            return None

    except requests.exceptions.Timeout:
        print("  [TIMEOUT] Ollama nie odpowiedziała w ciągu 120s")
        print("  [INFO] Pierwsze uruchomienie może trwać dłużej (ładowanie modelu)")
        return None
    except requests.exceptions.ConnectionError:
        return None
    except Exception as e:
        print(f"  [ERROR] Błąd podczas generowania feedbacku: {e}")
        return None
