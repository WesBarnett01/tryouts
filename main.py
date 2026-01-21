#!/usr/bin/env python3
"""
LIBS Element Identification Analysis

This script runs the complete analysis pipeline to identify elements in
LIBS (Laser-Induced Breakdown Spectroscopy) data from multiple standards.

Each standard is assumed to be doped with a DIFFERENT element. The analysis
finds peaks that are UNIQUE to each standard (much stronger in one standard
compared to others) to identify the doped element.

Usage:
    python run_analysis.py

Output:
    - Console output with analysis results
    - plots/10_identification_summary.png - Visual summary of identifications
"""

from pathlib import Path
import numpy as np

# Import from our modular package
from libs_analysis import (
    # Data loading
    load_reference_spectral_lines,
    load_standard_data,
    # Baseline correction
    apply_als_baseline_correction,
    # Unique peak analysis (the key algorithm)
    find_unique_peaks_per_standard,
    match_unique_peaks_to_elements,
    # Plotting
    create_identification_summary_plot,
    create_regression_analysis_plot
)


def main():
    """
    Run the complete LIBS element identification pipeline.
    """
    print("=" * 80)
    print("         LIBS ELEMENT IDENTIFICATION PIPELINE")
    print("=" * 80)
    print("\nThis analysis identifies doped elements by finding peaks")
    print("that are UNIQUE to each standard (much stronger than in others).")
    print("=" * 80)

    # ==========================================================================
    # CONFIGURATION
    # ==========================================================================

    # Data directories
    data_dir = Path('data/standards')
    reference_dir = Path('data/reference')
    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)

    # Standards to analyze (excluding D which has no signal)
    standards_to_analyze = ['StandardA', 'StandardB', 'StandardC']

    # ALS baseline correction parameters
    ALS_LAMBDA = 1e7    # Smoothness (higher = smoother baseline)
    ALS_P = 0.001       # Asymmetry (smaller = baseline sinks lower)

    # Unique peak detection parameters
    RATIO_THRESHOLD = 2.0       # Peak must be 2x stronger than in other standards
    MIN_INTENSITY = 20          # Minimum absolute intensity for a peak
    PROMINENCE_THRESHOLD = 10   # Minimum peak prominence

    # Element matching
    TOLERANCE_NM = 0.35         # Wavelength matching tolerance

    # ==========================================================================
    # STEP 1: LOAD REFERENCE DATABASE
    # ==========================================================================

    print("\n" + "-" * 80)
    print("STEP 1: Loading reference spectral line database")
    print("-" * 80)

    reference_lines = load_reference_spectral_lines(reference_dir)

    # ==========================================================================
    # STEP 2: LOAD AND PREPROCESS ALL STANDARDS
    # ==========================================================================

    print("\n" + "-" * 80)
    print("STEP 2: Loading and preprocessing standard spectra")
    print("-" * 80)

    all_standards_data = {}

    for std_name in standards_to_analyze:
        std_dir = data_dir / std_name

        if not std_dir.exists():
            print(f"  WARNING: {std_name} directory not found, skipping")
            continue

        print(f"\n  Processing {std_name}...")

        # Load raw data
        wavelengths, mean_sample, mean_bg = load_standard_data(std_dir)

        if wavelengths is None:
            print(f"    ERROR: Could not load data for {std_name}")
            continue

        # Background subtraction
        bg_subtracted = mean_sample - mean_bg

        # ALS baseline correction
        corrected, baseline = apply_als_baseline_correction(
            wavelengths, bg_subtracted, lam=ALS_LAMBDA, p=ALS_P
        )

        # Store processed data
        all_standards_data[std_name] = {
            'wavelengths': wavelengths,
            'intensities': corrected,
            'raw_sample': mean_sample,
            'raw_bg': mean_bg,
            'baseline': baseline
        }

        print(f"    Loaded: {len(wavelengths)} points, range {wavelengths[0]:.1f}-{wavelengths[-1]:.1f} nm")
        print(f"    Max intensity after correction: {corrected.max():.1f}")

    if not all_standards_data:
        print("\nERROR: No standards loaded! Check data directory.")
        return

    # ==========================================================================
    # STEP 3: FIND UNIQUE PEAKS PER STANDARD
    # ==========================================================================

    print("\n" + "-" * 80)
    print("STEP 3: Finding unique peaks for each standard")
    print("-" * 80)

    unique_peaks_results = find_unique_peaks_per_standard(
        all_standards_data,
        prominence_threshold=PROMINENCE_THRESHOLD,
        ratio_threshold=RATIO_THRESHOLD,
        min_intensity=MIN_INTENSITY
    )

    # ==========================================================================
    # STEP 4: MATCH UNIQUE PEAKS TO ELEMENTS
    # ==========================================================================

    print("\n" + "-" * 80)
    print("STEP 4: Matching unique peaks to reference elements")
    print("-" * 80)

    identification_results = match_unique_peaks_to_elements(
        unique_peaks_results,
        reference_lines,
        tolerance_nm=TOLERANCE_NM
    )

    # ==========================================================================
    # STEP 5: GENERATE SUMMARY
    # ==========================================================================

    print("\n" + "=" * 80)
    print("                    FINAL IDENTIFICATION SUMMARY")
    print("=" * 80)

    print("\n  {:<15} {:<15} {:<12} {}".format(
        "Standard", "Element", "Confidence", "Evidence"
    ))
    print("  " + "-" * 65)

    for std_name in sorted(all_standards_data.keys()):
        result = identification_results.get(std_name, {})
        element = result.get('identified_element', 'None')
        confidence = result.get('confidence', 'UNKNOWN')

        # Get evidence
        unique_data = unique_peaks_results.get(std_name, {})
        unique_peaks = unique_data.get('unique_peaks', [])

        if unique_peaks:
            n_peaks = len(unique_peaks)
            max_ratio = max(p['ratio'] for p in unique_peaks)
            evidence = f"{n_peaks} peaks, {max_ratio:.1f}x"
        else:
            evidence = "-"

        print("  {:<15} {:<15} {:<12} {}".format(
            std_name, element or 'None', confidence, evidence
        ))

    print("\n" + "=" * 80)

    # ==========================================================================
    # STEP 6: CREATE VISUALIZATION
    # ==========================================================================

    print("\nGenerating identification summary plot...")

    output_path = output_dir / '10_identification_summary.png'
    create_identification_summary_plot(
        all_standards_data,
        identification_results,
        unique_peaks_results,
        output_path=str(output_path)
    )

    # ==========================================================================
    # STEP 7: CREATE REGRESSION ANALYSIS PLOT
    # ==========================================================================

    print("\nGenerating regression analysis plot...")

    regression_path = output_dir / '11_regression_analysis.png'
    create_regression_analysis_plot(
        all_standards_data,
        identification_results,
        unique_peaks_results,
        output_path=str(regression_path)
    )

    print("\n" + "=" * 80)
    print("                         ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to:")
    print(f"  - {output_path}")
    print(f"  - {regression_path}")


if __name__ == '__main__':
    main()
