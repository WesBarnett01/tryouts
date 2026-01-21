#!/usr/bin/env python3
"""
================================================================================
STEP 5: FINAL VISUALIZATION & VALIDATION
================================================================================

This script creates comprehensive visualizations to validate the results.

INPUT:
    - step4_output.pkl (from Step 4)

OUTPUT:
    - plots/step5_final_summary.png - Complete analysis summary
    - plots/step5_validation.png - Validation plots showing uniqueness
    - prints final results summary

WHAT THIS STEP DOES:
    1. Creates summary plot showing identified elements for each standard
    2. Creates validation plot showing that peaks are truly unique
    3. Prints final identification table

WHY VALIDATION MATTERS:
    - Confirms that identified element peaks really are unique to that standard
    - Shows the intensity at the element's wavelength across ALL standards
    - A valid identification should show one bar much higher than others
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pickle


def create_summary_plot(preprocessed_data, identification_results,
                        unique_peaks_results, output_path):
    """
    Create comprehensive summary showing identified elements.
    """
    standards = sorted(preprocessed_data.keys())
    n_standards = len(standards)

    fig, axes = plt.subplots(n_standards, 1, figsize=(16, 4*n_standards))
    if n_standards == 1:
        axes = [axes]

    # Colors for elements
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

        # Get results
        id_result = identification_results.get(std_name, {})
        identified = id_result.get('identified_element')
        confidence = id_result.get('confidence', 'UNKNOWN')

        unique_data = unique_peaks_results.get(std_name, {})
        unique_peaks = unique_data.get('unique_peaks', [])

        # Determine color
        if identified:
            elem_base = identified.split()[0]
            color = elem_colors.get(elem_base, elem_colors['default'])
        else:
            color = elem_colors['default']

        # Mark unique peaks
        for peak in unique_peaks[:15]:
            ax.axvline(x=peak['wavelength'], color=color, alpha=0.4, linewidth=1.5)

            if peak['ratio'] > 5:
                idx = np.argmin(np.abs(wavelengths - peak['wavelength']))
                ax.annotate(
                    f"{peak['wavelength']:.1f}",
                    xy=(peak['wavelength'], spectrum[idx]),
                    xytext=(0, 10), textcoords='offset points',
                    fontsize=7, ha='center', color=color, rotation=45
                )

        # Title
        if identified:
            title = f"{std_name}: {identified} ({confidence} confidence)"
            title_color = color
        elif confidence == 'NO_SIGNAL':
            title = f"{std_name}: NO SIGNAL DETECTED"
            title_color = 'gray'
        else:
            title = f"{std_name}: UNIDENTIFIED"
            title_color = 'gray'

        ax.set_title(title, fontsize=12, fontweight='bold', color=title_color)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)

        # Info box
        if unique_peaks:
            info = f"Unique peaks: {len(unique_peaks)}\nMax ratio: {unique_peaks[0]['ratio']:.1f}x"
        else:
            info = "No unique peaks"

        ax.text(0.02, 0.95, info, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle('FINAL ELEMENT IDENTIFICATION SUMMARY\n'
                 '(Vertical lines mark unique peaks for each standard)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Summary plot saved to: {output_path}")
    plt.close()


def create_validation_plot(preprocessed_data, identification_results,
                           unique_peaks_results, output_path):
    """
    Create validation plot showing that identified peaks are truly unique.

    For each identified element, shows a bar chart of intensity at that
    element's strongest wavelength across ALL standards. A valid identification
    shows one bar much higher than the others.
    """
    # Find standards with identifications
    identified_standards = []
    for std_name, result in identification_results.items():
        if (result.get('identified_element') and
            result.get('confidence') not in ['NO_SIGNAL', 'NO_MATCHES', 'NO_UNIQUE_PEAKS']):
            identified_standards.append(std_name)

    if not identified_standards:
        print("  No valid identifications - skipping validation plot")
        return

    n_identified = len(identified_standards)
    all_standards = sorted(preprocessed_data.keys())

    # Colors
    elem_colors = {
        'Cr': '#d62728', 'Pb': '#2ca02c', 'Zn': '#1f77b4',
        'Cu': '#ff7f0e', 'Cd': '#9467bd', 'Fe': '#8c564b',
        'Ni': '#e377c2', 'default': '#7f7f7f'
    }

    fig, axes = plt.subplots(1, n_identified, figsize=(6*n_identified, 5))
    if n_identified == 1:
        axes = [axes]

    for i, target_std in enumerate(sorted(identified_standards)):
        ax = axes[i]

        result = identification_results[target_std]
        element = result['identified_element']
        unique_data = unique_peaks_results[target_std]
        unique_peaks = unique_data.get('unique_peaks', [])

        if not unique_peaks:
            continue

        # Get strongest unique peak
        strongest = unique_peaks[0]
        peak_wl = strongest['wavelength']
        peak_idx = strongest['index']

        # Get intensity at this wavelength for ALL standards
        intensities = []
        labels = []

        for std_name in all_standards:
            data = preprocessed_data[std_name]
            intensity = data['corrected'][peak_idx]
            intensities.append(intensity)
            labels.append(std_name.replace('Standard', ''))

        # Get color
        elem_base = element.split()[0]
        color = elem_colors.get(elem_base, elem_colors['default'])

        # Create bar chart
        x_pos = np.arange(len(all_standards))
        bars = ax.bar(x_pos, intensities, color=color, alpha=0.7, edgecolor='black')

        # Highlight the target standard
        target_idx = all_standards.index(target_std)
        bars[target_idx].set_alpha(1.0)
        bars[target_idx].set_edgecolor(color)
        bars[target_idx].set_linewidth(2)

        # Add value labels
        for j, (bar, intensity) in enumerate(zip(bars, intensities)):
            height = bar.get_height()
            label = f'{intensity:.0f}'
            if j == target_idx:
                label += '\n(target)'
            ax.annotate(label,
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9,
                       fontweight='bold' if j == target_idx else 'normal')

        # Calculate ratio
        other_intensities = [intensities[j] for j in range(len(intensities)) if j != target_idx]
        other_max = max(other_intensities) if other_intensities else 0
        ratio = intensities[target_idx] / other_max if other_max > 0 else float('inf')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.set_xlabel('Standard')
        ax.set_ylabel('Intensity')
        ax.set_title(f'{target_std}: {element}\nPeak @ {peak_wl:.1f} nm ({ratio:.1f}x unique)',
                    fontsize=11, fontweight='bold', color=color)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

    fig.suptitle('VALIDATION: Peak Uniqueness Across Standards\n'
                 '(Each element\'s strongest peak should appear mainly in one standard)',
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  Validation plot saved to: {output_path}")
    plt.close()


def main():
    """
    Main function for Step 5: Final visualization.
    """
    print("=" * 80)
    print("STEP 5: FINAL VISUALIZATION & VALIDATION")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Load data from Step 4
    # -------------------------------------------------------------------------
    print("\nLoading data from Step 4...")

    with open('step4_output.pkl', 'rb') as f:
        step4_data = pickle.load(f)

    preprocessed_data = step4_data['preprocessed_data']
    unique_peaks_results = step4_data['unique_peaks_results']
    identification_results = step4_data['identification_results']

    print(f"  Loaded {len(preprocessed_data)} standards")

    # -------------------------------------------------------------------------
    # Create visualizations
    # -------------------------------------------------------------------------
    output_dir = Path('plots')
    output_dir.mkdir(exist_ok=True)

    print("\nCreating visualizations...")

    # Summary plot
    create_summary_plot(
        preprocessed_data,
        identification_results,
        unique_peaks_results,
        output_dir / 'step5_final_summary.png'
    )

    # Validation plot
    create_validation_plot(
        preprocessed_data,
        identification_results,
        unique_peaks_results,
        output_dir / 'step5_validation.png'
    )

    # -------------------------------------------------------------------------
    # Print Final Results
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("                    FINAL IDENTIFICATION RESULTS")
    print("=" * 80)

    print("\n  {:<15} {:<15} {:<12} {:<25}".format(
        "Standard", "Element", "Confidence", "Evidence"
    ))
    print("  " + "-" * 67)

    for std_name in sorted(preprocessed_data.keys()):
        result = identification_results.get(std_name, {})
        identified = result.get('identified_element')
        confidence = result.get('confidence', 'UNKNOWN')

        # Get evidence
        unique_data = unique_peaks_results.get(std_name, {})
        unique_peaks = unique_data.get('unique_peaks', [])

        if unique_peaks:
            n_peaks = len(unique_peaks)
            max_ratio = unique_peaks[0]['ratio']
            evidence = f"{n_peaks} unique peaks, {max_ratio:.1f}x ratio"
        else:
            evidence = "-"

        print("  {:<15} {:<15} {:<12} {:<25}".format(
            std_name,
            identified or 'None',
            confidence,
            evidence
        ))

    print("\n" + "=" * 80)

    # -------------------------------------------------------------------------
    # Interpretation Guide
    # -------------------------------------------------------------------------
    print("\n  INTERPRETATION GUIDE:")
    print("  " + "-" * 40)
    print("  Confidence levels:")
    print("    HIGH   - 3+ peaks match element")
    print("    MEDIUM - 2 peaks match, or 1 peak with >10x ratio")
    print("    LOW    - Single weak match")
    print("")
    print("  If results seem wrong, check:")
    print("    1. Step 2 preprocessing plot - is baseline correction good?")
    print("    2. Step 3 unique peaks plot - are peaks really unique?")
    print("    3. Step 4 element matching - are wavelengths matching correctly?")
    print("    4. Step 5 validation plot - is one bar much higher than others?")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nOutput files saved to plots/ directory:")
    print("  - step2_preprocessing.png")
    print("  - step3_unique_peaks.png")
    print("  - step4_element_matching.png")
    print("  - step5_final_summary.png")
    print("  - step5_validation.png")


if __name__ == '__main__':
    main()
