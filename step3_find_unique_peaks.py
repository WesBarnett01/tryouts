#!/usr/bin/env python3
"""
================================================================================
STEP 3: FIND UNIQUE PEAKS PER STANDARD
================================================================================

This script finds peaks that are UNIQUE to each standard - the key insight!

INPUT:
    - step2_output.pkl (from Step 2)

OUTPUT:
    - Prints unique peaks found for each standard
    - Saves plot: plots/step3_unique_peaks.png
    - Saves intermediate data to step3_output.pkl for next step

WHAT THIS STEP DOES:
    Since each standard is doped with a DIFFERENT element, we look for peaks
    that are MUCH STRONGER in one standard compared to all others.

    For example:
    - If StandardA is doped with Zinc, Zinc peaks will be strong in A but weak in B,C
    - If StandardB is doped with Copper, Copper peaks will be strong in B but weak in A,C

THE KEY ALGORITHM:
    For each standard:
    1. Find all peaks above a threshold
    2. For each peak, compare its intensity to the same wavelength in OTHER standards
    3. If the peak is significantly stronger (e.g., 2x or more) in this standard,
       it's likely from the doped element -> mark it as "unique"

WHY THIS MATTERS:
    - Matrix elements (C, H, O, Ca, etc.) appear in ALL standards at similar levels
    - Only the DOPED element should appear uniquely strong in one standard
    - This differential approach is much more robust than absolute thresholds

PARAMETERS TO TUNE:
    - RATIO_THRESHOLD: How many times stronger must a peak be? (default: 2.0x)
    - MIN_INTENSITY: Minimum absolute intensity to consider (default: 20)
    - PROMINENCE_THRESHOLD: Minimum peak prominence (default: 10)

WHAT COULD GO WRONG HERE:
    - If RATIO_THRESHOLD is too high, we miss real peaks
    - If RATIO_THRESHOLD is too low, we get false positives from noise
    - If MIN_INTENSITY is too high, we miss weak but real peaks
    - If spectra are misaligned between standards, ratios will be wrong
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle


def find_unique_peaks(all_standards_data,
                      prominence_threshold=10,
                      ratio_threshold=2.0,
                      min_intensity=20):
    """
    Find peaks that are UNIQUE to each standard.

    KEY INSIGHT: Each standard has a different doped element.
    That element's peaks should be MUCH stronger in that standard
    compared to all others.

    PARAMETERS:
    -----------
    all_standards_data : dict
        Data for each standard, with keys: 'wavelengths', 'corrected'

    prominence_threshold : float
        Minimum peak prominence (height above local baseline)

    ratio_threshold : float
        Peak must be this many times stronger than in other standards

    min_intensity : float
        Minimum absolute intensity for a peak

    RETURNS:
    --------
    dict with results for each standard:
        - 'unique_peaks': list of unique peak dicts
        - 'all_peaks': list of all detected peak dicts
        - 'has_signal': bool (does this standard have any signal?)
    """
    standards = sorted(all_standards_data.keys())
    wavelengths = all_standards_data[standards[0]]['wavelengths']

    results = {}

    print("\n" + "-" * 70)
    print("UNIQUE PEAK DETECTION")
    print("-" * 70)
    print(f"Parameters:")
    print(f"  Ratio threshold:     {ratio_threshold}x (must be this much stronger)")
    print(f"  Min intensity:       {min_intensity}")
    print(f"  Prominence threshold: {prominence_threshold}")

    for target_std in standards:
        print(f"\n{'='*50}")
        print(f"Analyzing {target_std}")
        print(f"{'='*50}")

        target_spectrum = all_standards_data[target_std]['corrected']
        other_spectra = [all_standards_data[s]['corrected']
                         for s in standards if s != target_std]

        # Check if standard has meaningful signal
        max_intensity = target_spectrum.max()
        if max_intensity < min_intensity:
            print(f"  WARNING: Max intensity = {max_intensity:.1f} < {min_intensity}")
            print(f"  This standard may be blank/control or have data issues")
            results[target_std] = {
                'unique_peaks': [],
                'all_peaks': [],
                'has_signal': False,
                'max_intensity': max_intensity
            }
            continue

        # -----------------------------------------------------------------
        # STEP 3A: Find all peaks in this standard
        # -----------------------------------------------------------------
        print(f"\n  [3A] Finding peaks...")

        # Use 85th percentile as threshold
        intensity_threshold = np.percentile(target_spectrum, 85)
        print(f"       Intensity threshold (85th percentile): {intensity_threshold:.1f}")

        all_peaks = []
        for i in range(5, len(target_spectrum) - 5):
            # Check if this is a local maximum
            is_max = (target_spectrum[i] > target_spectrum[i-1] and
                     target_spectrum[i] > target_spectrum[i+1])

            if is_max and target_spectrum[i] > intensity_threshold:
                # Calculate prominence (height above local minimum)
                local_min = min(target_spectrum[max(0, i-10):i+10])
                prominence = target_spectrum[i] - local_min

                if prominence > prominence_threshold:
                    all_peaks.append({
                        'index': i,
                        'wavelength': wavelengths[i],
                        'intensity': target_spectrum[i],
                        'prominence': prominence
                    })

        print(f"       Found {len(all_peaks)} peaks above threshold")

        # -----------------------------------------------------------------
        # STEP 3B: Find UNIQUE peaks (much stronger than in other standards)
        # -----------------------------------------------------------------
        print(f"\n  [3B] Filtering for UNIQUE peaks...")

        unique_peaks = []
        for peak in all_peaks:
            idx = peak['index']
            target_intensity = peak['intensity']
            peak_wl = peak['wavelength']

            # Get intensity at this wavelength in ALL other standards
            other_intensities = [spec[idx] for spec in other_spectra]
            other_max = max(other_intensities)
            other_mean = np.mean(other_intensities)

            # Calculate ratio
            if other_max > 1:
                ratio = target_intensity / other_max
            else:
                ratio = target_intensity if target_intensity > 0 else 0

            # Is this peak unique?
            if ratio >= ratio_threshold and target_intensity >= min_intensity:
                unique_peaks.append({
                    'index': idx,
                    'wavelength': peak_wl,
                    'intensity': target_intensity,
                    'prominence': peak['prominence'],
                    'other_max': other_max,
                    'other_mean': other_mean,
                    'ratio': ratio
                })

        # Sort by ratio (most unique first)
        unique_peaks.sort(key=lambda x: x['ratio'], reverse=True)

        results[target_std] = {
            'unique_peaks': unique_peaks,
            'all_peaks': all_peaks,
            'has_signal': True,
            'max_intensity': max_intensity
        }

        print(f"       Found {len(unique_peaks)} UNIQUE peaks (out of {len(all_peaks)} total)")

        if unique_peaks:
            print(f"\n  Top 10 most unique peaks:")
            print(f"  {'Wavelength':<12} {'Intensity':<12} {'Other Max':<12} {'Ratio':<10}")
            print(f"  {'-'*46}")
            for peak in unique_peaks[:10]:
                print(f"  {peak['wavelength']:<12.2f} {peak['intensity']:<12.1f} "
                      f"{peak['other_max']:<12.1f} {peak['ratio']:<10.1f}x")
        else:
            print(f"  No unique peaks found!")
            print(f"  This could mean:")
            print(f"    - This standard is not doped (control/blank)")
            print(f"    - The doping concentration is too low")
            print(f"    - The ratio_threshold is too high")

    return results


def main():
    """
    Main function for Step 3: Find unique peaks.
    """
    print("=" * 80)
    print("STEP 3: FIND UNIQUE PEAKS PER STANDARD")
    print("=" * 80)

    # Configuration - TUNE THESE IF RESULTS ARE WRONG
    RATIO_THRESHOLD = 2.0       # Peak must be 2x stronger than other standards
    MIN_INTENSITY = 20          # Minimum absolute intensity
    PROMINENCE_THRESHOLD = 10   # Minimum peak prominence

    # -------------------------------------------------------------------------
    # Load data from Step 2
    # -------------------------------------------------------------------------
    print("\nLoading data from Step 2...")

    with open('step2_output.pkl', 'rb') as f:
        step2_data = pickle.load(f)

    preprocessed_data = step2_data['preprocessed_data']
    reference_lines = step2_data['reference_lines']

    print(f"  Loaded {len(preprocessed_data)} standards: {list(preprocessed_data.keys())}")

    # Prepare data in format expected by find_unique_peaks
    all_standards_data = {}
    for std_name, data in preprocessed_data.items():
        all_standards_data[std_name] = {
            'wavelengths': data['wavelengths'],
            'corrected': data['corrected']
        }

    # -------------------------------------------------------------------------
    # Find unique peaks
    # -------------------------------------------------------------------------
    unique_peaks_results = find_unique_peaks(
        all_standards_data,
        prominence_threshold=PROMINENCE_THRESHOLD,
        ratio_threshold=RATIO_THRESHOLD,
        min_intensity=MIN_INTENSITY
    )

    # -------------------------------------------------------------------------
    # Create visualization
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Creating visualization...")

    standards = sorted(all_standards_data.keys())
    n_standards = len(standards)

    fig, axes = plt.subplots(n_standards, 1, figsize=(16, 4*n_standards))
    if n_standards == 1:
        axes = [axes]

    colors = {'StandardA': '#1f77b4', 'StandardB': '#ff7f0e',
              'StandardC': '#2ca02c', 'StandardD': '#d62728'}

    for i, std_name in enumerate(standards):
        ax = axes[i]
        data = all_standards_data[std_name]
        wavelengths = data['wavelengths']
        spectrum = data['corrected']
        result = unique_peaks_results[std_name]

        # Plot spectrum
        ax.plot(wavelengths, spectrum, color='#333333', linewidth=0.5, alpha=0.7)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)

        # Mark unique peaks
        unique_peaks = result['unique_peaks']
        color = colors.get(std_name, 'red')

        for peak in unique_peaks[:15]:  # Show top 15
            ax.axvline(x=peak['wavelength'], color=color, alpha=0.5, linewidth=1.5)

            # Annotate peaks with ratio > 5
            if peak['ratio'] > 5:
                ax.annotate(
                    f"{peak['wavelength']:.1f}\n({peak['ratio']:.1f}x)",
                    xy=(peak['wavelength'], peak['intensity']),
                    xytext=(0, 10), textcoords='offset points',
                    fontsize=7, ha='center', color=color
                )

        # Title and labels
        n_unique = len(unique_peaks)
        if result['has_signal']:
            title = f"{std_name}: {n_unique} unique peaks found"
        else:
            title = f"{std_name}: NO SIGNAL (blank/control?)"

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)

        # Info box
        if unique_peaks:
            top_peak = unique_peaks[0]
            info = (f"Unique peaks: {n_unique}\n"
                   f"Strongest @ {top_peak['wavelength']:.1f} nm\n"
                   f"Ratio: {top_peak['ratio']:.1f}x")
        else:
            info = "No unique peaks"

        ax.text(0.02, 0.95, info, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle('STEP 3: UNIQUE PEAK DETECTION\n'
                 f'(Ratio threshold: {RATIO_THRESHOLD}x, Min intensity: {MIN_INTENSITY})',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / 'step3_unique_peaks.png', dpi=150, bbox_inches='tight')
    print(f"  Saved plot to: plots/step3_unique_peaks.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"\n  {'Standard':<15} {'Has Signal':<12} {'Total Peaks':<12} {'Unique Peaks':<12}")
    print(f"  {'-'*51}")
    for std_name in standards:
        result = unique_peaks_results[std_name]
        has_signal = "Yes" if result['has_signal'] else "NO"
        total = len(result['all_peaks'])
        unique = len(result['unique_peaks'])
        print(f"  {std_name:<15} {has_signal:<12} {total:<12} {unique:<12}")

    # -------------------------------------------------------------------------
    # Save output for next step
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("Saving output for Step 4...")

    output = {
        'preprocessed_data': preprocessed_data,
        'unique_peaks_results': unique_peaks_results,
        'reference_lines': reference_lines,
        'parameters': {
            'ratio_threshold': RATIO_THRESHOLD,
            'min_intensity': MIN_INTENSITY,
            'prominence_threshold': PROMINENCE_THRESHOLD
        }
    }

    with open('step3_output.pkl', 'wb') as f:
        pickle.dump(output, f)

    print("  Saved to: step3_output.pkl")

    print("\n" + "=" * 80)
    print("STEP 3 COMPLETE")
    print("=" * 80)
    print("\nNext: Run step4_match_elements.py")


if __name__ == '__main__':
    main()
