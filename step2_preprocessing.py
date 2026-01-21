#!/usr/bin/env python3
"""
================================================================================
STEP 2: PREPROCESSING - BACKGROUND SUBTRACTION & BASELINE CORRECTION
================================================================================

This script removes background noise and baseline drift from the spectra.

INPUT:
    - step1_output.pkl (from Step 1)

OUTPUT:
    - Prints preprocessing results
    - Saves plot: plots/step2_preprocessing.png
    - Saves intermediate data to step2_output.pkl for next step

WHAT THIS STEP DOES:
    1. BACKGROUND SUBTRACTION: Remove the "blank" signal (measured without sample)
       - sample_minus_bg = raw_sample - raw_background
       - This removes instrument noise and ambient light

    2. BASELINE CORRECTION (ALS method): Remove slowly-varying baseline drift
       - The baseline is a smooth curve that follows the "bottom" of the spectrum
       - Peaks sit ON TOP of this baseline
       - We subtract the baseline to isolate just the peaks

WHY THIS MATTERS:
    - Raw spectra have both peaks (what we want) and baseline drift (noise)
    - Without correction, we might mistake baseline variations for real peaks
    - Proper correction gives us clean peaks that we can accurately measure
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle
from scipy import sparse
from scipy.sparse.linalg import spsolve


def als_baseline(intensities, lam=1e7, p=0.001, max_iterations=10):
    """
    Asymmetric Least Squares (ALS) baseline correction.

    This finds a smooth curve that follows the BOTTOM of the spectrum,
    ignoring the peaks.

    HOW IT WORKS:
    1. Start with a smooth curve
    2. Points ABOVE the curve (peaks) are penalized heavily
    3. Points BELOW the curve (baseline) are weighted normally
    4. This pushes the curve DOWN to hug the baseline
    5. Repeat until stable

    PARAMETERS:
    -----------
    intensities : array
        The spectrum data

    lam (lambda) : float (default: 1e7)
        Smoothness parameter
        - HIGHER = smoother baseline (less wiggly)
        - LOWER = baseline follows more detail

    p : float (default: 0.001)
        Asymmetry parameter
        - This is what makes it "asymmetric"
        - p = 0.001 means peaks are penalized 1000x more than baseline
        - SMALLER p = baseline sinks lower (ignores peaks more)

    RETURNS:
    --------
    baseline : array
        The estimated baseline curve
    """
    n = len(intensities)
    y = np.asarray(intensities)

    # Create smoothness matrix (penalizes wiggliness)
    diag = np.ones(n)
    D = sparse.diags([diag, -2*diag, diag], [0, 1, 2], shape=(n-2, n))
    H = lam * D.T @ D

    # Initialize weights
    w = np.ones(n)

    # Iteratively refine
    for iteration in range(max_iterations):
        W = sparse.diags(w, 0)
        z = spsolve((W + H).tocsc(), w * y)

        # Update weights: peaks get low weight, baseline gets high weight
        residuals = y - z
        w_new = p * (residuals > 0) + (1 - p) * (residuals <= 0)

        if np.allclose(w, w_new, rtol=1e-6):
            break
        w = w_new

    return z


def main():
    """
    Main function for Step 2: Preprocessing.
    """
    print("=" * 80)
    print("STEP 2: PREPROCESSING")
    print("=" * 80)

    # Configuration
    ALS_LAMBDA = 1e7    # Smoothness (higher = smoother)
    ALS_P = 0.001       # Asymmetry (smaller = baseline sinks lower)

    # -------------------------------------------------------------------------
    # Load data from Step 1
    # -------------------------------------------------------------------------
    print("\nLoading data from Step 1...")

    with open('step1_output.pkl', 'rb') as f:
        step1_data = pickle.load(f)

    raw_data = step1_data['raw_data']
    reference_lines = step1_data['reference_lines']

    print(f"  Loaded {len(raw_data)} standards: {list(raw_data.keys())}")

    # -------------------------------------------------------------------------
    # 2A: Background Subtraction
    # -------------------------------------------------------------------------
    print("\n[2A] Background Subtraction")
    print("-" * 40)
    print("  Subtracting background (blank) measurement from each sample...")
    print("  Formula: bg_subtracted = raw_sample - raw_background")

    preprocessed_data = {}

    for std_name, data in raw_data.items():
        wavelengths = data['wavelengths']
        raw_sample = data['raw_sample']
        raw_bg = data['raw_bg']

        # Background subtraction
        bg_subtracted = raw_sample - raw_bg

        preprocessed_data[std_name] = {
            'wavelengths': wavelengths,
            'raw_sample': raw_sample,
            'raw_bg': raw_bg,
            'bg_subtracted': bg_subtracted
        }

        print(f"\n  {std_name}:")
        print(f"    Raw sample max:      {raw_sample.max():.1f}")
        print(f"    Raw background max:  {raw_bg.max():.1f}")
        print(f"    After BG subtraction: {bg_subtracted.min():.1f} to {bg_subtracted.max():.1f}")

    # -------------------------------------------------------------------------
    # 2B: Baseline Correction (ALS)
    # -------------------------------------------------------------------------
    print("\n[2B] Baseline Correction (ALS Method)")
    print("-" * 40)
    print(f"  Parameters: lambda={ALS_LAMBDA:.0e}, p={ALS_P}")
    print("  This removes slowly-varying baseline drift...")

    for std_name, data in preprocessed_data.items():
        wavelengths = data['wavelengths']
        bg_subtracted = data['bg_subtracted']

        # Calculate baseline
        baseline = als_baseline(bg_subtracted, lam=ALS_LAMBDA, p=ALS_P)

        # Subtract baseline
        corrected = bg_subtracted - baseline

        # Store results
        data['baseline'] = baseline
        data['corrected'] = corrected

        print(f"\n  {std_name}:")
        print(f"    Before baseline correction: {bg_subtracted.min():.1f} to {bg_subtracted.max():.1f}")
        print(f"    After baseline correction:  {corrected.min():.1f} to {corrected.max():.1f}")
        print(f"    Baseline range:             {baseline.min():.1f} to {baseline.max():.1f}")

    # -------------------------------------------------------------------------
    # Create visualization
    # -------------------------------------------------------------------------
    print("\n[2C] Creating visualization...")

    n_standards = len(preprocessed_data)
    fig, axes = plt.subplots(n_standards, 3, figsize=(18, 4*n_standards))

    for i, (std_name, data) in enumerate(sorted(preprocessed_data.items())):
        wl = data['wavelengths']

        # Column 1: Raw data
        ax1 = axes[i, 0]
        ax1.plot(wl, data['raw_sample'], 'b-', alpha=0.7, label='Raw Sample')
        ax1.plot(wl, data['raw_bg'], 'r-', alpha=0.7, label='Background')
        ax1.set_title(f'{std_name}: Raw Data')
        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('Intensity')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Column 2: After background subtraction + baseline
        ax2 = axes[i, 1]
        ax2.plot(wl, data['bg_subtracted'], 'b-', alpha=0.7, label='BG Subtracted')
        ax2.plot(wl, data['baseline'], 'r-', linewidth=2, label='Baseline (ALS)')
        ax2.set_title(f'{std_name}: BG Subtracted + Baseline Fit')
        ax2.set_xlabel('Wavelength (nm)')
        ax2.set_ylabel('Intensity')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Column 3: Final corrected spectrum
        ax3 = axes[i, 2]
        ax3.plot(wl, data['corrected'], 'g-', alpha=0.8)
        ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax3.set_title(f'{std_name}: FINAL (Baseline Corrected)')
        ax3.set_xlabel('Wavelength (nm)')
        ax3.set_ylabel('Intensity')
        ax3.grid(True, alpha=0.3)

        # Highlight max peak
        max_idx = np.argmax(data['corrected'])
        max_wl = wl[max_idx]
        max_int = data['corrected'][max_idx]
        ax3.annotate(f'Max: {max_int:.0f}\n@ {max_wl:.1f}nm',
                    xy=(max_wl, max_int), xytext=(10, 10),
                    textcoords='offset points', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

    fig.suptitle('STEP 2: PREPROCESSING\n(Raw → Background Subtracted → Baseline Corrected)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / 'step2_preprocessing.png', dpi=150, bbox_inches='tight')
    print(f"  Saved plot to: plots/step2_preprocessing.png")
    plt.close()

    # -------------------------------------------------------------------------
    # Save output for next step
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Saving output for Step 3...")

    output = {
        'preprocessed_data': preprocessed_data,
        'reference_lines': reference_lines,
        'parameters': {
            'als_lambda': ALS_LAMBDA,
            'als_p': ALS_P
        }
    }

    with open('step2_output.pkl', 'wb') as f:
        pickle.dump(output, f)

    print("  Saved to: step2_output.pkl")

    print("\n" + "=" * 80)
    print("STEP 2 COMPLETE")
    print("=" * 80)
    print("\nNext: Run step3_find_unique_peaks.py")


if __name__ == '__main__':
    main()
