"""
Analiza formy cwiczenia - porownanie z referencjami
"""

import sys
from pathlib import Path
import numpy as np
import pickle

sys.path.append(str(Path(__file__).parent.parent / 'reference'))
from create_reference_dataset import calculate_reference_biomechanics


def compare_with_reference(user_landmarks, exercise_name, reference_file='exercise_references.pkl'):
    """
    Porownuje landmarks uzytkownika z referencyjnymi wartosciami

    """

    with open(reference_file, 'rb') as f:
        references = pickle.load(f)


    ref_data = references[exercise_name]
    ref_metrics = ref_data['metrics']

    # obliczanie metryk biomechanicznych
    user_metrics = calculate_reference_biomechanics(user_landmarks)

    # Porownaj metryki
    analysis = {
        'exercise_name': exercise_name,
        'user_frames': user_landmarks.shape[0],
        'reference_frames': ref_data['total_frames'],
        'reference_videos': ref_data['num_videos'],
        'joint_analysis': {},
        'position_analysis': {},
        'symmetry_analysis': {},
        'overall_score': 0.0,
        'issues': [],
        'feedback': []
    }

    # === ANALIZA KATOW STAWOW ===

    joint_scores = []

    for joint_name in ref_metrics['joint_angles'].keys():
        ref_stats = ref_metrics['joint_angles'][joint_name]
        user_stats = user_metrics['joint_angles'][joint_name]

        # Oblobliczanie odchylenie od referencji
        mean_diff = abs(user_stats['mean'] - ref_stats['mean'])

        # sprawdzanie czy uzytkownik miesci sie w zakresie referencyjnym
        ref_range = (ref_stats['q25'], ref_stats['q75'])  
        user_mean = user_stats['mean']

        in_range = ref_range[0] <= user_mean <= ref_range[1]

        # obliczanie score (0-100)
        # Im mniejsza roznica, tym lepszy score
        max_acceptable_diff = 30.0  # stopnie
        score = max(0, 100 * (1 - mean_diff / max_acceptable_diff))
        joint_scores.append(score)

        analysis['joint_analysis'][joint_name] = {
            'user_mean': user_stats['mean'],
            'user_std': user_stats['std'],
            'ref_mean': ref_stats['mean'],
            'ref_std': ref_stats['std'],
            'ref_range': ref_range,
            'difference': mean_diff,
            'in_range': in_range,
            'score': score
        }

        # generowanie feedbacku dla znaczacych odchylen
        if mean_diff > 15.0:  # Znaczace odchylenie
            direction = "wiekszy" if user_mean > ref_stats['mean'] else "mniejszy"

            # Tlumaczenie nazw stawow
            joint_names_pl = {
                'left_shoulder': 'lewy bark',
                'right_shoulder': 'prawy bark',
                'left_elbow': 'lewy lokiec',
                'right_elbow': 'prawy lokiec',
                'left_hip': 'lewe biodro',
                'right_hip': 'prawe biodro',
                'left_knee': 'lewe kolano',
                'right_knee': 'prawe kolano',
                'torso': 'tulow'
            }

            joint_pl = joint_names_pl.get(joint_name, joint_name)

            issue = {
                'type': 'joint_angle',
                'joint': joint_name,
                'severity': 'high' if mean_diff > 25 else 'medium',
                'message': f'{joint_pl}: {user_mean:.1f}° (powinno ~{ref_stats["mean"]:.1f}°, roznica {mean_diff:.1f}°)'
            }
            analysis['issues'].append(issue)

    # === ANALIZA POZYCJI ===

    position_scores = []

    for pos_name in ref_metrics['positions'].keys():
        ref_stats = ref_metrics['positions'][pos_name]

        # sprawdzanie czy user_metrics ma ten klucz 
        if pos_name not in user_metrics['positions']:
            continue

        user_stats = user_metrics['positions'][pos_name]

        mean_diff = abs(user_stats['mean'] - ref_stats['mean'])

        # normalizacja roznic wzgledem zakresu referencyjnego
        ref_range_size = ref_stats['max'] - ref_stats['min']
        if ref_range_size > 0:
            normalized_diff = mean_diff / ref_range_size
        else:
            normalized_diff = 0

        score = max(0, 100 * (1 - normalized_diff))
        position_scores.append(score)

        analysis['position_analysis'][pos_name] = {
            'user_mean': user_stats['mean'],
            'ref_mean': ref_stats['mean'],
            'difference': mean_diff,
            'normalized_diff': normalized_diff,
            'score': score
        }

        # Feedback dla znaczacych odchylen pozycji
        if normalized_diff > 0.3:  # 30% zakresu
            pos_names_pl = {
                'hip_height': 'wysokosc bioder',
                'stance_width': 'rozstaw nog',
                'arm_span': 'rozpiętość ramion',
                'shoulder_height': 'wysokość ramion'
            }

            pos_pl = pos_names_pl.get(pos_name, pos_name)
            direction = "wieksza" if user_stats['mean'] > ref_stats['mean'] else "mniejsza"

            issue = {
                'type': 'position',
                'position': pos_name,
                'severity': 'high' if normalized_diff > 0.5 else 'medium',
                'message': f'{pos_pl}: {direction} niz reference ({user_stats["mean"]:.3f} vs {ref_stats["mean"]:.3f})'
            }
            analysis['issues'].append(issue)

    # === ANALIZA SYMETRII ===

    symmetry_scores = []

    for sym_name in ref_metrics['symmetry'].keys():
        ref_values = ref_metrics['symmetry'][sym_name]
        user_values = user_metrics['symmetry'][sym_name]

        # porownywanie sredniej asymetrii
        ref_mean_asym = ref_values['mean']
        user_mean_asym = user_values['mean']

        # Dobra symetria: uzytkownik ma podobna lub mniejsza asymetrie niz reference
        asymmetry_diff = user_mean_asym - ref_mean_asym

        score = max(0, 100 * (1 - user_mean_asym / 30.0))  # Max 30 stopni asymetrii
        symmetry_scores.append(score)

        analysis['symmetry_analysis'][sym_name] = {
            'user_mean_diff': user_mean_asym,
            'user_max_diff': user_values['max'],
            'ref_mean_diff': ref_mean_asym,
            'ref_max_diff': ref_values['max'],
            'score': score
        }

        # Feedback dla duzej asymetrii
        if user_mean_asym > 20.0:  # >20 stopni sredniej asymetrii
            sym_names_pl = {
                'shoulder_lr_diff': 'asymetria barkow',
                'elbow_lr_diff': 'asymetria lokci',
                'hip_lr_diff': 'asymetria bioder',
                'knee_lr_diff': 'asymetria kolan'
            }

            sym_pl = sym_names_pl.get(sym_name, sym_name)

            issue = {
                'type': 'symmetry',
                'symmetry': sym_name,
                'severity': 'high' if user_mean_asym > 30 else 'medium',
                'message': f'{sym_pl}: {user_mean_asym:.1f}° (powinno <15°)'
            }
            analysis['issues'].append(issue)

    # === OBLICZANIE OGOLNEGO SCORE ===

    all_scores = joint_scores + position_scores + symmetry_scores
    analysis['overall_score'] = np.mean(all_scores) if all_scores else 0.0

    # === GENEROWANIE OGOLNEGO FEEDBACKU ===

    if analysis['overall_score'] >= 85:
        analysis['feedback'].append("Swietna forma! Wykonanie bardzo zblizone do wzorca.")
    elif analysis['overall_score'] >= 70:
        analysis['feedback'].append("Dobra forma, ale sa obszary do poprawy.")
    elif analysis['overall_score'] >= 50:
        analysis['feedback'].append("Forma wymaga poprawy w kilku aspektach.")
    else:
        analysis['feedback'].append("Forma wymaga znaczacej poprawy.")

    # dodanie liczby znalezionych problemow
    if len(analysis['issues']) > 0:
        analysis['feedback'].append(f"Znaleziono {len(analysis['issues'])} problemow do poprawy.")

    return analysis


def format_analysis_report(analysis):
    """
    Formatuje analize do czytelnego raportu tekstowego
    """

    if 'error' in analysis:
        return f"BLAD: {analysis['error']}"

    report = []
    report.append("=" * 80)
    report.append(f"ANALIZA FORMY: {analysis['exercise_name'].upper()}")
    report.append("=" * 80)
    report.append("")

    # Ogolny wynik
    score = analysis['overall_score']
    report.append(f"OGOLNA OCENA: {score:.1f}/100")
    report.append("")

    # Feedback
    report.append("PODSUMOWANIE:")
    for feedback in analysis['feedback']:
        report.append(f"  - {feedback}")
    report.append("")

    # Problemy
    if len(analysis['issues']) > 0:
        report.append("ZNALEZIONE PROBLEMY:")
        report.append("")

        # grupowanie problemow
        high_issues = [i for i in analysis['issues'] if i['severity'] == 'high']
        medium_issues = [i for i in analysis['issues'] if i['severity'] == 'medium']

        if high_issues:
            report.append("  WAZNE (wymagaja poprawy):")
            for issue in high_issues:
                report.append(f"    - {issue['message']}")
            report.append("")

        if medium_issues:
            report.append("  SREDNIE:")
            for issue in medium_issues:
                report.append(f"    - {issue['message']}")
            report.append("")
    else:
        report.append("Nie znaleziono znaczacych problemow!")
        report.append("")

    # Szczegoly katow stawow
    report.append("-" * 80)
    report.append("SZCZEGOLY - KATY STAWOW:")
    report.append("")

    for joint_name, data in analysis['joint_analysis'].items():
        status = "OK" if data['in_range'] else "PROBLEM"
        report.append(f"  {joint_name:20s}: {data['user_mean']:6.1f}° "
                     f"(ref: {data['ref_mean']:6.1f}°, "
                     f"score: {data['score']:5.1f}) [{status}]")

    report.append("")

    # Szczegoly pozycji
    report.append("-" * 80)
    report.append("SZCZEGOLY - POZYCJE:")
    report.append("")

    for pos_name, data in analysis['position_analysis'].items():
        report.append(f"  {pos_name:20s}: {data['user_mean']:6.3f} "
                     f"(ref: {data['ref_mean']:6.3f}, "
                     f"score: {data['score']:5.1f})")

    report.append("")

    # Szczegoly symetrii
    report.append("-" * 80)
    report.append("SZCZEGOLY - SYMETRIA L/R:")
    report.append("")

    for sym_name, data in analysis['symmetry_analysis'].items():
        status = "OK" if data['user_mean_diff'] < 15 else "ASYMETRIA"
        report.append(f"  {sym_name:20s}: {data['user_mean_diff']:5.1f}° "
                     f"(ref: {data['ref_mean_diff']:5.1f}°, "
                     f"score: {data['score']:5.1f}) [{status}]")

    report.append("")
    report.append("=" * 80)

    return "\n".join(report)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Analizuje forme cwiczenia porownujac z referencjami'
    )
    parser.add_argument('landmarks_file', type=str,
                       help='Plik .npy z landmarks uzytkownika')
    parser.add_argument('exercise_name', type=str,
                       help='Nazwa cwiczenia')
    parser.add_argument('--references', type=str, default='exercise_references.pkl',
                       help='Plik z referencjami (default: exercise_references.pkl)')

    args = parser.parse_args()

    # wczytanie landmarks
    user_landmarks = np.load(args.landmarks_file)

    print(f"Wczytano landmarks: {user_landmarks.shape}")
    print(f"Cwiczenie: {args.exercise_name}")
    print()

    # wykonanie analizy
    analysis = compare_with_reference(
        user_landmarks,
        args.exercise_name,
        args.references
    )

    # wyswietlanie raportu
    report = format_analysis_report(analysis)
    print(report)

    # zapisanie do pliku
    output_file = f"form_analysis_{args.exercise_name}.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\nRaport zapisany do: {output_file}")