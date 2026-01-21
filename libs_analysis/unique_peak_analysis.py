"""
Unique Peak Analysis Module

The KEY validation approach for identifying doped elements when each
standard contains a DIFFERENT element.

This finds peaks that are UNIQUE to each standard (much stronger in
one standard compared to others).
"""

import numpy as np
from .element_matching import TARGET_ELEMENTS, MATRIX_ELEMENTS


def find_unique_peaks_per_standard(all_standards_data, prominence_threshold=10,
                                    ratio_threshold=2.0, min_intensity=20):
    """
    Find peaks that are UNIQUE to each standard.

    KEY INSIGHT:
    ------------
    Each standard is doped with a DIFFERENT element. Therefore, the doped
    element's peaks should appear MUCH STRONGER in that standard compared
    to others.

    This approach does NOT assume any concentration ordering (A < B < C < D).
    Instead, it finds peaks that are at least `ratio_threshold` times stronger
    in one standard compared to all others.

    PARAMETERS:
    -----------
    all_standards_data : dict
        Dictionary with standard names as keys, containing:
        - 'wavelengths': array
        - 'intensities': array (baseline-corrected)
    prominence_threshold : float
        Minimum prominence for peak detection (default: 10)
    ratio_threshold : float
        How many times stronger a peak must be vs other standards (default: 2.0x)
    min_intensity : float
        Minimum absolute intensity for a peak (default: 20)

    RETURNS:
    --------
    dict with unique peaks for each standard:
        - 'unique_peaks': list of peak info dicts
        - 'has_signal': bool
        - 'total_peaks': int
        - 'max_intensity': float
    """
    print("\n" + "=" * 80)
    print("UNIQUE PEAK ANALYSIS")
    print("=" * 80)
    print("\nFinding peaks that are UNIQUE to each standard...")
    print(f"  - Ratio threshold: {ratio_threshold}x (peak must be this much stronger than in other standards)")
    print(f"  - Minimum intensity: {min_intensity}")
    print("-" * 80)

    standards = sorted(all_standards_data.keys())
    wavelengths = all_standards_data[standards[0]]['wavelengths']

    results = {}

    for target_std in standards:
        target_spectrum = all_standards_data[target_std]['intensities']
        other_spectra = [all_standards_data[s]['intensities'] for s in standards if s != target_std]

        # Check if this standard has meaningful signal
        if target_spectrum.max() < min_intensity:
            print(f"\n{target_std}: NO SIGNIFICANT SIGNAL (max={target_spectrum.max():.1f})")
            print(f"  This may be a blank/control sample or data collection issue")
            results[target_std] = {
                'unique_peaks': [],
                'has_signal': False,
                'max_intensity': target_spectrum.max()
            }
            continue

        # Find peaks in target standard
        threshold = np.percentile(target_spectrum, 85)
        peaks_idx = []

        for i in range(5, len(target_spectrum) - 5):
            if target_spectrum[i] > target_spectrum[i-1] and target_spectrum[i] > target_spectrum[i+1]:
                if target_spectrum[i] > threshold:
                    local_min = min(target_spectrum[max(0, i-10):i+10])
                    prominence = target_spectrum[i] - local_min
                    if prominence > prominence_threshold:
                        peaks_idx.append(i)

        # Find UNIQUE peaks
        unique_peaks = []
        for idx in peaks_idx:
            target_intensity = target_spectrum[idx]
            peak_wl = wavelengths[idx]

            # Get max intensity at this wavelength in other standards
            other_max = max(spec[idx] for spec in other_spectra)

            # Calculate ratio
            if other_max > 1:
                ratio = target_intensity / other_max
            else:
                ratio = target_intensity if target_intensity > 0 else 0

            # Check if unique
            if ratio >= ratio_threshold and target_intensity >= min_intensity:
                unique_peaks.append({
                    'wavelength': peak_wl,
                    'intensity': target_intensity,
                    'other_max': other_max,
                    'ratio': ratio,
                    'index': idx
                })

        # Sort by ratio (most unique first)
        unique_peaks.sort(key=lambda x: x['ratio'], reverse=True)

        results[target_std] = {
            'unique_peaks': unique_peaks,
            'has_signal': True,
            'total_peaks': len(peaks_idx),
            'max_intensity': target_spectrum.max()
        }

        print(f"\n{target_std}: {len(unique_peaks)} unique peaks (out of {len(peaks_idx)} total)")
        if unique_peaks:
            print(f"  Top 5 most unique:")
            for p in unique_peaks[:5]:
                print(f"    {p['wavelength']:.2f} nm: {p['intensity']:.1f} ({p['ratio']:.1f}x stronger)")

    return results


def match_unique_peaks_to_elements(unique_peaks_results, reference_lines, tolerance_nm=0.35):
    """
    Match unique peaks to reference elements and determine the dominant
    element for each standard.

    VALIDATION CRITERIA:
    -------------------
    An element is considered CONFIRMED if:
    1. Multiple unique peaks (>=2) match the same element -> HIGH confidence
    2. Two peaks match -> MEDIUM confidence
    3. Single very strong match (ratio > 10x) -> MEDIUM confidence
    4. Single weak match -> LOW confidence

    PARAMETERS:
    -----------
    unique_peaks_results : dict
        Results from find_unique_peaks_per_standard()
    reference_lines : list
        Reference spectral line database
    tolerance_nm : float
        Wavelength matching tolerance (default: 0.35 nm)

    RETURNS:
    --------
    dict with element identification results for each standard:
        - 'identified_element': str or None
        - 'confidence': str ('HIGH', 'MEDIUM', 'LOW', 'NO_SIGNAL', etc.)
        - 'element_matches': dict of element -> match data
        - 'all_matches_sorted': list of (element, data) tuples
    """
    print("\n" + "=" * 80)
    print("ELEMENT IDENTIFICATION FROM UNIQUE PEAKS")
    print("=" * 80)

    # Filter reference to target elements
    target_elem_list = list(TARGET_ELEMENTS.keys()) + list(MATRIX_ELEMENTS.keys())
    constrained_ref = [r for r in reference_lines if r['element'] in target_elem_list]

    results = {}

    for std_name, data in unique_peaks_results.items():
        print(f"\n{'-' * 60}")
        print(f"{std_name}")
        print(f"{'-' * 60}")

        if not data['has_signal']:
            print("  No signal - cannot identify elements")
            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_SIGNAL',
                'element_matches': {}
            }
            continue

        unique_peaks = data['unique_peaks']

        if not unique_peaks:
            print("  No unique peaks found")
            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_UNIQUE_PEAKS',
                'element_matches': {}
            }
            continue

        # Match each peak to elements
        element_matches = {}

        for peak in unique_peaks:
            peak_wl = peak['wavelength']
            matches = []

            for ref in constrained_ref:
                distance = abs(ref['wavelength_nm'] - peak_wl)
                if distance <= tolerance_nm:
                    matches.append({
                        'element': ref['element'],
                        'ref_wavelength': ref['wavelength_nm'],
                        'ref_intensity': ref['intensity'],
                        'distance': distance
                    })

            if matches:
                # Sort by reference intensity (strongest line first), then distance
                matches.sort(key=lambda x: (-x['ref_intensity'], x['distance']))
                best = matches[0]

                elem = best['element']
                if elem not in element_matches:
                    element_matches[elem] = []

                element_matches[elem].append({
                    'peak_wavelength': peak_wl,
                    'peak_intensity': peak['intensity'],
                    'peak_ratio': peak['ratio'],
                    'ref_wavelength': best['ref_wavelength'],
                    'ref_intensity': best['ref_intensity']
                })

        # Determine dominant element
        if element_matches:
            # Score each element
            element_scores = {}
            for elem, matches in element_matches.items():
                n_matches = len(matches)
                avg_ratio = np.mean([m['peak_ratio'] for m in matches])
                max_ratio = max(m['peak_ratio'] for m in matches)
                total_intensity = sum(m['peak_intensity'] for m in matches)
                score = n_matches * avg_ratio

                element_scores[elem] = {
                    'score': score,
                    'n_matches': n_matches,
                    'avg_ratio': avg_ratio,
                    'max_ratio': max_ratio,
                    'total_intensity': total_intensity,
                    'matches': matches
                }

            # Sort by score
            sorted_elements = sorted(element_scores.items(), key=lambda x: x[1]['score'], reverse=True)

            # Determine confidence
            top_elem, top_data = sorted_elements[0]

            if top_data['n_matches'] >= 3:
                confidence = 'HIGH'
            elif top_data['n_matches'] >= 2:
                confidence = 'MEDIUM'
            elif top_data['max_ratio'] > 10:
                confidence = 'MEDIUM'
            else:
                confidence = 'LOW'

            # Print results
            print(f"  Element matches:")
            for elem, edata in sorted_elements[:5]:
                print(f"    {elem}: {edata['n_matches']} peaks, avg_ratio={edata['avg_ratio']:.1f}x, score={edata['score']:.1f}")

            print(f"\n  >>> IDENTIFIED: {top_elem} ({confidence} confidence)")
            print(f"      Evidence: {top_data['n_matches']} unique peaks, up to {top_data['max_ratio']:.1f}x stronger")

            results[std_name] = {
                'identified_element': top_elem,
                'confidence': confidence,
                'element_matches': element_scores,
                'all_matches_sorted': sorted_elements
            }
        else:
            print("  No element matches found")
            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_MATCHES',
                'element_matches': {}
            }

    return results
