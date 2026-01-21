#!/usr/bin/env python3
"""
================================================================================
STEP 4: MATCH UNIQUE PEAKS TO ELEMENTS
================================================================================

This script matches the unique peaks (from Step 3) to known element wavelengths.

INPUT:
    - step3_output.pkl (from Step 3)

OUTPUT:
    - Prints element identification results
    - Saves plot: plots/step4_element_matching.png
    - Saves intermediate data to step4_output.pkl for final visualization

WHAT THIS STEP DOES:
    For each standard's unique peaks:
    1. Look up each peak wavelength in the reference database
    2. Find which element(s) have spectral lines near that wavelength
    3. Count how many unique peaks match each element
    4. The element with the most (and strongest) matches is likely the doped element

THE MATCHING ALGORITHM:
    1. For each unique peak wavelength, search reference database within TOLERANCE_NM
    2. If multiple elements match, prefer the one with higher reference intensity
    3. Tally matches per element
    4. Score elements by: (number of matches) x (average ratio)

CONFIDENCE LEVELS (based on score separation from runner-up):
    - HIGH:      Top score >= 2x runner-up score
    - MEDIUM:    Top score >= 1.3x runner-up score
    - AMBIGUOUS: Top score < 1.3x runner-up (reports both candidates)

IMPROVEMENTS:
    1. Strongest-line verification: Penalizes elements whose strongest lines are missing
    2. Ionization state comparison: Compares both neutral (I) and ionized (II) states
    3. Score-ratio confidence: Confidence based on separation from runner-up
    4. Regression analysis: Verifies detected vs reference intensity correlation (R²)

TARGET ELEMENTS (what we're looking for):
    Heavy metals: Cd, Cu, Zn, Cr, Ni, As, Hg, Pb

MATRIX ELEMENTS (expected in all samples):
    C, H, O, N, K, Ca, Mg, Na, Fe

PARAMETERS TO TUNE:
    - TOLERANCE_NM: How close must a peak be to a reference line? (default: 0.35 nm)

WHAT COULD GO WRONG HERE:
    - TOLERANCE_NM too large: multiple elements match, hard to distinguish
    - TOLERANCE_NM too small: miss valid matches due to calibration drift
    - Reference database incomplete: element not in database
    - Wrong element identified: another element has similar wavelength
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
from collections import defaultdict


# =============================================================================
# CONFIGURATION
# =============================================================================

# Strongest-line verification parameters
MIN_STRONGEST_LINES_FRACTION = 0.4  # Require 40% of top 5 lines present
MISSING_STRONGEST_LINE_PENALTY = 0.5  # Penalty if #1 strongest line is missing

# Score separation thresholds for confidence
SCORE_RATIO_HIGH = 2.0      # Top score must be 2x runner-up for HIGH confidence
SCORE_RATIO_MEDIUM = 1.3    # Top score must be 1.3x runner-up for MEDIUM confidence

# Regression analysis parameters
MIN_POINTS_FOR_REGRESSION = 3  # Need at least 3 matches to compute meaningful R²
R2_HIGH_THRESHOLD = 0.7        # R² >= 0.7 indicates strong correlation
R2_MEDIUM_THRESHOLD = 0.4      # R² >= 0.4 indicates moderate correlation
R2_PENALTY_THRESHOLD = 0.2     # R² < 0.2 applies penalty to score


# =============================================================================
# ELEMENT DEFINITIONS
# =============================================================================

# Target elements - the heavy metals we're trying to identify
TARGET_ELEMENTS = {
    'Cd I': 'Cadmium (neutral)',
    'Cd II': 'Cadmium (ionized)',
    'Cu I': 'Copper (neutral)',
    'Cu II': 'Copper (ionized)',
    'Zn I': 'Zinc (neutral)',
    'Zn II': 'Zinc (ionized)',
    'Cr I': 'Chromium (neutral)',
    'Cr II': 'Chromium (ionized)',
    'Ni I': 'Nickel (neutral)',
    'Ni II': 'Nickel (ionized)',
    'As I': 'Arsenic (neutral)',
    'As II': 'Arsenic (ionized)',
    'Hg I': 'Mercury (neutral)',
    'Hg II': 'Mercury (ionized)',
    'Pb I': 'Lead (neutral)',
    'Pb II': 'Lead (ionized)',
}

# Matrix elements - expected in all organic samples
MATRIX_ELEMENTS = {
    'C I': 'Carbon (neutral)',
    'C II': 'Carbon (ionized)',
    'H I': 'Hydrogen',
    'O I': 'Oxygen (neutral)',
    'O II': 'Oxygen (ionized)',
    'N I': 'Nitrogen (neutral)',
    'N II': 'Nitrogen (ionized)',
    'K I': 'Potassium (neutral)',
    'Ca I': 'Calcium (neutral)',
    'Ca II': 'Calcium (ionized)',
    'Mg I': 'Magnesium (neutral)',
    'Mg II': 'Magnesium (ionized)',
    'Na I': 'Sodium (neutral)',
    'Fe I': 'Iron (neutral)',
    'Fe II': 'Iron (ionized)',
}


# =============================================================================
# HELPER FUNCTIONS FOR IMPROVEMENTS
# =============================================================================

def get_base_element(element_name):
    """Extract base element from 'Fe I' -> 'Fe'"""
    return element_name.split()[0]


def get_element_strongest_lines(element_name, reference_lines, wavelength_range, n_lines=5):
    """
    Get the N strongest lines for an element within the spectral range.
    Returns list of reference lines sorted by intensity (strongest first).
    """
    min_wl, max_wl = wavelength_range

    element_lines = [
        ref for ref in reference_lines
        if ref['element'] == element_name
        and min_wl <= ref['wavelength_nm'] <= max_wl
    ]

    # Sort by intensity (highest first)
    element_lines.sort(key=lambda x: x['intensity'], reverse=True)

    return element_lines[:n_lines]


def verify_strongest_lines_present(element_name, detected_peaks, reference_lines,
                                   wavelength_range, tolerance_nm, n_top=5):
    """
    Verify that the element's strongest lines are present in detected peaks.

    Returns:
        - fraction_present: fraction of top N lines that are detected
        - strongest_present: whether the #1 strongest line is present
        - details: list of which lines were found/missing
    """
    strongest_lines = get_element_strongest_lines(
        element_name, reference_lines, wavelength_range, n_lines=n_top
    )

    if not strongest_lines:
        return 1.0, True, []  # No lines in range, don't penalize

    detected_wls = [p['wavelength'] for p in detected_peaks]

    details = []
    n_found = 0
    strongest_present = False

    for i, ref_line in enumerate(strongest_lines):
        ref_wl = ref_line['wavelength_nm']
        ref_int = ref_line['intensity']

        # Check if this reference line matches any detected peak
        found = False
        matched_peak_wl = None
        for det_wl in detected_wls:
            if abs(det_wl - ref_wl) <= tolerance_nm:
                found = True
                matched_peak_wl = det_wl
                break

        if found:
            n_found += 1
            if i == 0:
                strongest_present = True

        details.append({
            'rank': i + 1,
            'ref_wavelength': ref_wl,
            'ref_intensity': ref_int,
            'found': found,
            'matched_at': matched_peak_wl
        })

    fraction_present = n_found / len(strongest_lines) if strongest_lines else 1.0

    return fraction_present, strongest_present, details


def group_by_base_element(element_scores):
    """
    Group element scores by base element (combining I and II states).
    Returns dict: base_element -> {'I': score_data, 'II': score_data}
    """
    grouped = defaultdict(dict)

    for elem_name, score_data in element_scores.items():
        parts = elem_name.split()
        if len(parts) == 2:
            base = parts[0]
            state = parts[1]
            grouped[base][state] = {
                'full_name': elem_name,
                **score_data
            }

    return grouped


def select_best_ionization_state(grouped_scores):
    """
    For each element, select the ionization state with the higher score.
    Returns list of (element_name, score_data) sorted by score.
    """
    best_per_element = []

    for base, states in grouped_scores.items():
        state_I = states.get('I', {})
        state_II = states.get('II', {})

        score_I = state_I.get('final_score', 0)
        score_II = state_II.get('final_score', 0)

        if score_I >= score_II and score_I > 0:
            best_per_element.append((state_I['full_name'], state_I))
        elif score_II > 0:
            best_per_element.append((state_II['full_name'], state_II))

    # Sort by final_score descending
    best_per_element.sort(key=lambda x: x[1]['final_score'], reverse=True)

    return best_per_element


def perform_regression_analysis(matches):
    """
    Perform Spearman rank correlation between detected peak intensities and reference intensities.

    Spearman correlation is more appropriate for LIBS than Pearson/linear regression because:
    - It only checks if ordering is preserved (higher ref → higher detected)
    - It's robust to nonlinear relationships caused by self-absorption
    - It doesn't require proportional scaling between ref and detected intensities
    - NIST reference intensities are relative values, not absolute

    Parameters:
        matches: list of match dicts with 'peak_intensity' and 'ref_intensity'

    Returns:
        - rho: Spearman correlation coefficient (-1 to 1, higher = better rank agreement)
        - p_value: statistical significance (lower = more significant)
        - n_points: number of data points used
        - correlation_data: dict with arrays for plotting
    """
    from scipy import stats

    n_points = len(matches)

    if n_points < MIN_POINTS_FOR_REGRESSION:
        return None, None, n_points, None

    # Extract intensities
    ref_intensities = np.array([m['ref_intensity'] for m in matches])
    peak_intensities = np.array([m['peak_intensity'] for m in matches])

    # Handle edge case: no variance in reference intensities
    if np.std(ref_intensities) == 0 or np.std(peak_intensities) == 0:
        return 0.0, 1.0, n_points, None

    # Perform Spearman rank correlation
    rho, p_value = stats.spearmanr(ref_intensities, peak_intensities)

    # Store data for potential plotting
    correlation_data = {
        'ref_intensities': ref_intensities,
        'peak_intensities': peak_intensities,
        'spearman_rho': rho,
        'p_value': p_value
    }

    return rho, p_value, n_points, correlation_data


def get_correlation_quality(spearman_rho, n_points):
    """
    Interpret Spearman correlation results and return a quality assessment.

    Spearman rho ranges from -1 to +1:
    - +1: Perfect positive rank correlation (higher ref → higher detected)
    - 0: No rank correlation
    - -1: Perfect negative rank correlation (higher ref → lower detected)

    NOTE: We only BOOST scores for good correlation, we don't penalize weak correlation.
    This is because LIBS reference intensities (from NIST) don't always correlate with
    actual detected intensities due to self-absorption, plasma conditions, etc.

    Returns:
        - quality: 'EXCELLENT', 'GOOD', 'MODERATE', 'WEAK', 'NEGATIVE', or 'INSUFFICIENT_DATA'
        - multiplier: score multiplier based on correlation quality
    """
    if n_points < MIN_POINTS_FOR_REGRESSION:
        return 'INSUFFICIENT_DATA', 1.0

    if spearman_rho is None:
        return 'INSUFFICIENT_DATA', 1.0

    # Negative correlation is suspicious (higher ref should mean higher detected)
    # but we don't heavily penalize - could be self-absorption
    if spearman_rho < 0:
        return 'NEGATIVE', 1.0  # No penalty, just flag it

    # Spearman rho thresholds (similar to R² but for rank correlation)
    if spearman_rho >= 0.7:
        return 'EXCELLENT', 1.3  # Strong positive rank correlation
    elif spearman_rho >= 0.4:
        return 'GOOD', 1.1  # Moderate positive rank correlation
    elif spearman_rho >= 0.2:
        return 'MODERATE', 1.0  # Weak positive rank correlation
    else:
        return 'WEAK', 1.0  # Very weak or no correlation


def calculate_confidence_from_score_ratio(sorted_elements):
    """
    Calculate confidence based on score separation between top candidates.

    Returns:
        - confidence: 'HIGH', 'MEDIUM', or 'AMBIGUOUS'
        - score_ratio: ratio of top score to runner-up
        - runner_up: the second-place element (if ambiguous)
    """
    if len(sorted_elements) == 0:
        return 'NO_MATCHES', 0, None

    if len(sorted_elements) == 1:
        return 'MEDIUM', float('inf'), None

    top_elem, top_data = sorted_elements[0]
    runner_up_elem, runner_up_data = sorted_elements[1]

    top_score = top_data['final_score']
    runner_up_score = runner_up_data['final_score']

    if runner_up_score > 0:
        score_ratio = top_score / runner_up_score
    else:
        score_ratio = float('inf')

    # Determine confidence based on score ratio
    if score_ratio >= SCORE_RATIO_HIGH:
        confidence = 'HIGH'
        runner_up = None
    elif score_ratio >= SCORE_RATIO_MEDIUM:
        confidence = 'MEDIUM'
        runner_up = None
    else:
        confidence = 'AMBIGUOUS'
        runner_up = (runner_up_elem, runner_up_data)

    return confidence, score_ratio, runner_up


def match_peaks_to_elements(unique_peaks_results, reference_lines, tolerance_nm=0.35, preprocessed_data=None):
    """
    Match unique peaks to reference elements.

    ALGORITHM:
    ----------
    For each standard:
    1. Get its unique peaks
    2. For each peak, find matching reference lines within tolerance
    3. Prefer matches with higher reference intensity (stronger lines)
    4. Count matches per element
    5. Score elements and determine the best match

    RETURNS:
    --------
    dict with identification results for each standard:
        - 'identified_element': str or None
        - 'confidence': str ('HIGH', 'MEDIUM', 'LOW', etc.)
        - 'element_matches': dict of element -> match data
        - 'all_peak_matches': list of all peak matching details
    """
    print("\n" + "=" * 70)
    print("ELEMENT MATCHING")
    print("=" * 70)
    print(f"Tolerance: +/- {tolerance_nm} nm")

    # Create constrained reference (only target + matrix elements)
    allowed_elements = set(TARGET_ELEMENTS.keys()) | set(MATRIX_ELEMENTS.keys())
    constrained_ref = [r for r in reference_lines if r['element'] in allowed_elements]

    print(f"\nReference database:")
    print(f"  Full database:    {len(reference_lines)} lines")
    print(f"  Constrained to:   {len(constrained_ref)} lines ({len(allowed_elements)} elements)")

    results = {}

    for std_name, data in unique_peaks_results.items():
        print(f"\n{'='*60}")
        print(f"{std_name}")
        print(f"{'='*60}")

        # Check for signal
        if not data.get('has_signal', True):
            print("  NO SIGNAL - cannot identify elements")
            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_SIGNAL',
                'element_matches': {},
                'all_peak_matches': []
            }
            continue

        unique_peaks = data.get('unique_peaks', [])

        if not unique_peaks:
            print("  No unique peaks to match")
            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_UNIQUE_PEAKS',
                'element_matches': {},
                'all_peak_matches': []
            }
            continue

        print(f"\n  Matching {len(unique_peaks)} unique peaks to reference database...")

        # Get wavelength range for strongest-line verification
        if preprocessed_data and std_name in preprocessed_data:
            wavelengths = preprocessed_data[std_name]['wavelengths']
            wavelength_range = (wavelengths.min(), wavelengths.max())
        else:
            # Fallback: estimate from detected peaks
            peak_wls = [p['wavelength'] for p in unique_peaks]
            wavelength_range = (min(peak_wls) - 50, max(peak_wls) + 50)

        # -----------------------------------------------------------------
        # STEP 4A: Match each peak to reference elements
        # -----------------------------------------------------------------
        element_matches = {}  # element -> list of matches
        all_peak_matches = []

        for peak in unique_peaks:
            peak_wl = peak['wavelength']

            # Find reference lines within tolerance
            candidates = []
            for ref in constrained_ref:
                distance = abs(ref['wavelength_nm'] - peak_wl)
                if distance <= tolerance_nm:
                    candidates.append({
                        'element': ref['element'],
                        'ref_wavelength': ref['wavelength_nm'],
                        'ref_intensity': ref['intensity'],
                        'distance': distance
                    })

            # Sort by reference intensity (strongest first), then distance
            candidates.sort(key=lambda x: (-x['ref_intensity'], x['distance']))

            peak_match = {
                'peak_wavelength': peak_wl,
                'peak_intensity': peak['intensity'],
                'peak_ratio': peak['ratio'],
                'candidates': candidates,
                'best_match': candidates[0] if candidates else None
            }
            all_peak_matches.append(peak_match)

            # Record match for the best candidate element
            if candidates:
                best = candidates[0]
                elem = best['element']

                if elem not in element_matches:
                    element_matches[elem] = []

                element_matches[elem].append({
                    'peak_wavelength': peak_wl,
                    'peak_intensity': peak['intensity'],
                    'peak_ratio': peak['ratio'],
                    'ref_wavelength': best['ref_wavelength'],
                    'ref_intensity': best['ref_intensity'],
                    'distance': best['distance']
                })

        # -----------------------------------------------------------------
        # STEP 4B: Score elements with strongest-line and regression verification
        # -----------------------------------------------------------------
        print(f"\n  Element match summary (with verification):")
        print(f"  {'Element':<10} {'Match':<6} {'Base':<7} {'Str%':<5} {'ρ':<6} {'Qual':<8} {'Final':<8}")
        print(f"  {'-'*58}")

        element_scores = {}
        for elem, matches in element_matches.items():
            n_matches = len(matches)
            avg_ratio = np.mean([m['peak_ratio'] for m in matches])
            max_ratio = max(m['peak_ratio'] for m in matches)
            total_intensity = sum(m['peak_intensity'] for m in matches)

            # Base score = number of matches * average ratio
            base_score = n_matches * avg_ratio

            # IMPROVEMENT 1: Strongest-line verification
            fraction_present, strongest_present, line_details = verify_strongest_lines_present(
                elem, unique_peaks, constrained_ref, wavelength_range, tolerance_nm
            )

            # Apply penalties for missing strong lines
            strongest_line_multiplier = 1.0
            if not strongest_present and len(line_details) > 0:
                # Heavy penalty for missing the #1 strongest line
                strongest_line_multiplier *= MISSING_STRONGEST_LINE_PENALTY

            if fraction_present < MIN_STRONGEST_LINES_FRACTION and len(line_details) >= 3:
                # Further penalty if not enough strong lines present
                strongest_line_multiplier *= (fraction_present / MIN_STRONGEST_LINES_FRACTION)

            # IMPROVEMENT 4: Spearman rank correlation analysis
            spearman_rho, p_value, n_corr_points, correlation_data = perform_regression_analysis(matches)
            correlation_quality, correlation_multiplier = get_correlation_quality(spearman_rho, n_corr_points)

            # Final score with all multipliers applied
            final_score = base_score * strongest_line_multiplier * correlation_multiplier

            element_scores[elem] = {
                'n_matches': n_matches,
                'avg_ratio': avg_ratio,
                'max_ratio': max_ratio,
                'total_intensity': total_intensity,
                'base_score': base_score,
                'strongest_line_fraction': fraction_present,
                'strongest_line_present': strongest_present,
                'strongest_line_multiplier': strongest_line_multiplier,
                'spearman_rho': spearman_rho,
                'correlation_p_value': p_value,
                'correlation_quality': correlation_quality,
                'correlation_multiplier': correlation_multiplier,
                'correlation_data': correlation_data,
                'final_score': final_score,
                'matches': matches,
                'line_details': line_details
            }

            # Mark if this is a target (heavy metal) or matrix element
            is_target = elem in TARGET_ELEMENTS
            marker = "*" if is_target else ""

            # Format Spearman rho for display
            rho_str = f"{spearman_rho:.2f}" if spearman_rho is not None else "n/a"

            print(f"  {elem:<10} {n_matches:<6} {base_score:<7.1f} {fraction_present*100:<5.0f} {rho_str:<6} {correlation_quality:<8} {final_score:<8.1f} {marker}")

        print(f"\n  * = Target element (heavy metal)")
        print(f"  Str% = strongest lines detected, ρ = Spearman rank correlation")
        print(f"  Qual = correlation quality (EXCELLENT/GOOD/MODERATE/WEAK/NEGATIVE)")

        # -----------------------------------------------------------------
        # STEP 4C: Compare ionization states (I vs II)
        # -----------------------------------------------------------------
        if element_scores:
            print(f"\n  Comparing ionization states...")

            # Group by base element and select best ionization state
            grouped = group_by_base_element(element_scores)
            best_per_element = select_best_ionization_state(grouped)

            # Show ionization state comparison for elements with both states
            for base, states in grouped.items():
                if 'I' in states and 'II' in states:
                    score_I = states['I'].get('final_score', 0)
                    score_II = states['II'].get('final_score', 0)
                    winner = 'I' if score_I >= score_II else 'II'
                    print(f"    {base}: I={score_I:.1f}, II={score_II:.1f} -> {base} {winner}")

            # -----------------------------------------------------------------
            # STEP 4D: Determine confidence from score separation
            # -----------------------------------------------------------------
            confidence, score_ratio, runner_up = calculate_confidence_from_score_ratio(best_per_element)

            if best_per_element:
                top_elem, top_data = best_per_element[0]
                is_target = top_elem in TARGET_ELEMENTS

                print(f"\n  >>> IDENTIFIED: {top_elem}")
                print(f"      Type: {'TARGET (heavy metal)' if is_target else 'Matrix element'}")
                print(f"      Confidence: {confidence}")
                if score_ratio != float('inf'):
                    print(f"      Score ratio vs runner-up: {score_ratio:.2f}x")
                print(f"      Evidence: {top_data['n_matches']} peaks, "
                      f"strongest lines: {top_data['strongest_line_fraction']*100:.0f}%")

                # Show Spearman correlation results
                rho = top_data.get('spearman_rho')
                corr_qual = top_data.get('correlation_quality', 'N/A')
                if rho is not None:
                    p_val = top_data.get('correlation_p_value', 1.0)
                    print(f"      Spearman correlation: ρ={rho:.3f} ({corr_qual}), p={p_val:.4f}")
                else:
                    print(f"      Spearman correlation: insufficient data points ({top_data['n_matches']} < {MIN_POINTS_FOR_REGRESSION})")

                # If ambiguous, also report the runner-up
                if confidence == 'AMBIGUOUS' and runner_up:
                    runner_up_elem, runner_up_data = runner_up
                    print(f"\n      AMBIGUOUS: Also consider {runner_up_elem}")
                    print(f"        Score: {runner_up_data['final_score']:.1f} vs {top_data['final_score']:.1f}")
                    print(f"        Matches: {runner_up_data['n_matches']} peaks")
                    rho_ru = runner_up_data.get('spearman_rho')
                    if rho_ru is not None:
                        print(f"        ρ: {rho_ru:.3f} ({runner_up_data.get('correlation_quality', 'N/A')})")

                # Show matched peaks
                print(f"\n      Matched peaks for {top_elem}:")
                for m in top_data['matches'][:5]:
                    print(f"        {m['peak_wavelength']:.2f} nm -> ref {m['ref_wavelength']:.2f} nm "
                          f"(det={m['peak_intensity']:.0f}, ref={m['ref_intensity']}, ratio={m['peak_ratio']:.1f}x)")

                # Show strongest-line verification details
                print(f"\n      Strongest-line verification for {top_elem}:")
                for detail in top_data.get('line_details', [])[:5]:
                    status = "FOUND" if detail['found'] else "MISSING"
                    print(f"        #{detail['rank']}: {detail['ref_wavelength']:.2f} nm "
                          f"(ref_int={detail['ref_intensity']}) -> {status}")

                results[std_name] = {
                    'identified_element': top_elem,
                    'confidence': confidence,
                    'score_ratio': score_ratio,
                    'runner_up': runner_up[0] if runner_up else None,
                    'element_scores': element_scores,
                    'best_per_element': best_per_element,
                    'all_peak_matches': all_peak_matches
                }
            else:
                results[std_name] = {
                    'identified_element': None,
                    'confidence': 'NO_MATCHES',
                    'element_scores': element_scores,
                    'all_peak_matches': all_peak_matches
                }
        else:
            print(f"\n  >>> NO MATCHES FOUND")
            print(f"      Possible reasons:")
            print(f"        - Peaks don't correspond to target elements")
            print(f"        - Tolerance too small (try increasing TOLERANCE_NM)")
            print(f"        - Element not in reference database")

            results[std_name] = {
                'identified_element': None,
                'confidence': 'NO_MATCHES',
                'element_scores': {},
                'all_peak_matches': all_peak_matches
            }

    return results


def main():
    """
    Main function for Step 4: Match peaks to elements.
    """
    print("=" * 80)
    print("STEP 4: MATCH UNIQUE PEAKS TO ELEMENTS")
    print("=" * 80)

    # Configuration - TUNE THIS IF MATCHING IS POOR
    TOLERANCE_NM = 0.35  # Wavelength matching tolerance

    # -------------------------------------------------------------------------
    # Load data from Step 3
    # -------------------------------------------------------------------------
    print("\nLoading data from Step 3...")

    with open('step3_output.pkl', 'rb') as f:
        step3_data = pickle.load(f)

    preprocessed_data = step3_data['preprocessed_data']
    unique_peaks_results = step3_data['unique_peaks_results']
    reference_lines = step3_data['reference_lines']

    print(f"  Loaded {len(unique_peaks_results)} standards")
    print(f"  Reference database: {len(reference_lines)} lines")

    # -------------------------------------------------------------------------
    # Match peaks to elements
    # -------------------------------------------------------------------------
    identification_results = match_peaks_to_elements(
        unique_peaks_results,
        reference_lines,
        tolerance_nm=TOLERANCE_NM,
        preprocessed_data=preprocessed_data
    )

    # -------------------------------------------------------------------------
    # Create visualization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Creating visualization...")

    standards = sorted(preprocessed_data.keys())
    n_standards = len(standards)

    fig, axes = plt.subplots(n_standards, 1, figsize=(16, 4*n_standards))
    if n_standards == 1:
        axes = [axes]

    # Colors for different elements
    elem_colors = {
        'Cr': '#d62728', 'Pb': '#2ca02c', 'Zn': '#1f77b4',
        'Cu': '#ff7f0e', 'Cd': '#9467bd', 'Fe': '#8c564b',
        'Ni': '#e377c2', 'Ca': '#bcbd22', 'Na': '#17becf',
        'default': '#7f7f7f'
    }

    for i, std_name in enumerate(standards):
        ax = axes[i]
        data = preprocessed_data[std_name]
        wavelengths = data['wavelengths']
        spectrum = data['corrected']

        # Plot spectrum
        ax.plot(wavelengths, spectrum, color='#333333', linewidth=0.5, alpha=0.7)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)

        # Get identification results
        id_result = identification_results.get(std_name, {})
        identified = id_result.get('identified_element')
        confidence = id_result.get('confidence', 'UNKNOWN')

        # Get unique peaks for this standard
        unique_data = unique_peaks_results.get(std_name, {})
        unique_peaks = unique_data.get('unique_peaks', [])

        # Determine color
        if identified:
            elem_base = identified.split()[0]
            color = elem_colors.get(elem_base, elem_colors['default'])
        else:
            color = elem_colors['default']

        # Mark matched peaks
        all_peak_matches = id_result.get('all_peak_matches', [])
        for pm in all_peak_matches[:15]:
            ax.axvline(x=pm['peak_wavelength'], color=color, alpha=0.4, linewidth=1.5)

            # Annotate with element if matched
            if pm['best_match'] and pm['peak_ratio'] > 5:
                elem = pm['best_match']['element']
                idx = np.argmin(np.abs(wavelengths - pm['peak_wavelength']))
                ax.annotate(
                    f"{elem}\n{pm['peak_wavelength']:.1f}",
                    xy=(pm['peak_wavelength'], spectrum[idx]),
                    xytext=(0, 10), textcoords='offset points',
                    fontsize=7, ha='center', color=color
                )

        # Get score ratio for display
        score_ratio = id_result.get('score_ratio', 0)
        runner_up = id_result.get('runner_up')

        # Title
        if identified:
            is_target = identified in TARGET_ELEMENTS
            elem_type = "HEAVY METAL" if is_target else "matrix"
            ratio_str = f", {score_ratio:.1f}x" if score_ratio and score_ratio != float('inf') else ""
            title = f"{std_name}: {identified} ({elem_type}) - {confidence}{ratio_str}"
            if confidence == 'AMBIGUOUS' and runner_up:
                title += f"\n(Also consider: {runner_up})"
        elif confidence == 'NO_SIGNAL':
            title = f"{std_name}: NO SIGNAL"
        elif confidence == 'NO_UNIQUE_PEAKS':
            title = f"{std_name}: No unique peaks found"
        else:
            title = f"{std_name}: UNIDENTIFIED"

        ax.set_title(title, fontsize=12, fontweight='bold', color=color)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)

        # Info box
        if identified:
            scores = id_result.get('element_scores', {})
            top_score = scores.get(identified, {})
            rho = top_score.get('spearman_rho')
            rho_str = f"{rho:.3f}" if rho is not None else "n/a"
            corr_qual = top_score.get('correlation_quality', 'N/A')
            info = (f"Element: {identified}\n"
                   f"Confidence: {confidence}\n"
                   f"Matches: {top_score.get('n_matches', 0)} peaks\n"
                   f"Strongest lines: {top_score.get('strongest_line_fraction', 0)*100:.0f}%\n"
                   f"Spearman ρ: {rho_str} ({corr_qual})")
            if score_ratio and score_ratio != float('inf'):
                info += f"\nScore ratio: {score_ratio:.1f}x"
        else:
            info = f"Status: {confidence}"

        ax.text(0.02, 0.95, info, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle('STEP 4: ELEMENT IDENTIFICATION\n'
                 f'(Wavelength tolerance: +/- {TOLERANCE_NM} nm)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / 'step4_element_matching.png', dpi=150, bbox_inches='tight')
    print(f"  Saved plot to: plots/step4_element_matching.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Final Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("IDENTIFICATION SUMMARY")
    print("=" * 70)

    print(f"\n  {'Standard':<12} {'Identified':<10} {'Confidence':<11} {'Ratio':<8} {'Str%':<6} {'ρ':<8} {'CorrQual':<10} {'Runner-up'}")
    print(f"  {'-'*88}")

    for std_name in standards:
        result = identification_results.get(std_name, {})
        identified = result.get('identified_element', 'None')
        confidence = result.get('confidence', 'UNKNOWN')
        score_ratio = result.get('score_ratio', 0)
        runner_up = result.get('runner_up', '-')

        if identified and identified in result.get('element_scores', {}):
            scores = result['element_scores'][identified]
            strong_pct = f"{scores['strongest_line_fraction']*100:.0f}%"
            rho = scores.get('spearman_rho')
            rho_str = f"{rho:.3f}" if rho is not None else "n/a"
            corr_qual = scores.get('correlation_quality', 'N/A')
        else:
            strong_pct = "-"
            rho_str = "-"
            corr_qual = "-"

        ratio_str = f"{score_ratio:.1f}x" if score_ratio and score_ratio != float('inf') else "-"
        runner_str = runner_up if runner_up else "-"

        print(f"  {std_name:<12} {identified or 'None':<10} {confidence:<11} {ratio_str:<8} {strong_pct:<6} {rho_str:<8} {corr_qual:<10} {runner_str}")

    # -------------------------------------------------------------------------
    # Save output for final visualization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Saving output for Step 5...")

    output = {
        'preprocessed_data': preprocessed_data,
        'unique_peaks_results': unique_peaks_results,
        'identification_results': identification_results,
        'reference_lines': reference_lines,
        'parameters': {
            'tolerance_nm': TOLERANCE_NM
        }
    }

    with open('step4_output.pkl', 'wb') as f:
        pickle.dump(output, f)

    print("  Saved to: step4_output.pkl")

    print("\n" + "=" * 80)
    print("STEP 4 COMPLETE")
    print("=" * 80)
    print("\nNext: Run step5_visualize.py")


if __name__ == '__main__':
    main()
