"""
Plotting Module

Visualization functions for LIBS element identification results.
"""

import numpy as np
import matplotlib.pyplot as plt


def create_identification_summary_plot(all_standards_data, identification_results,
                                        unique_peaks_results, output_path='plots/10_identification_summary.png'):
    """
    Create a comprehensive summary plot showing identified elements for each standard.

    PARAMETERS:
    -----------
    all_standards_data : dict
        Data for all standards (wavelengths, intensities)
    identification_results : dict
        Results from match_unique_peaks_to_elements()
    unique_peaks_results : dict
        Results from find_unique_peaks_per_standard()
    output_path : str
        Path to save the plot
    """
    standards = sorted(all_standards_data.keys())
    n_standards = len(standards)

    fig, axes = plt.subplots(n_standards, 1, figsize=(16, 4*n_standards))
    if n_standards == 1:
        axes = [axes]

    # Color scheme for different elements
    colors_elem = {
        'Cr': '#d62728',  # Red for Chromium
        'Pb': '#2ca02c',  # Green for Lead
        'Zn': '#1f77b4',  # Blue for Zinc
        'Cu': '#ff7f0e',  # Orange for Copper
        'Cd': '#9467bd',  # Purple for Cadmium
        'Fe': '#8c564b',  # Brown for Iron
        'Ni': '#e377c2',  # Pink for Nickel
        'default': '#7f7f7f'  # Gray for others
    }

    for i, std_name in enumerate(standards):
        ax = axes[i]
        data = all_standards_data[std_name]
        wavelengths = data['wavelengths']
        spectrum = data['intensities']

        # Plot spectrum
        ax.plot(wavelengths, spectrum, color='#333333', linewidth=0.5, alpha=0.7)
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

        # Get identification results
        id_result = identification_results.get(std_name, {})
        identified = id_result.get('identified_element', None)
        confidence = id_result.get('confidence', 'UNKNOWN')

        # Get unique peaks
        unique_data = unique_peaks_results.get(std_name, {})
        unique_peaks = unique_data.get('unique_peaks', [])

        # Determine color for identified element
        if identified:
            elem_base = identified.split()[0]
            color = colors_elem.get(elem_base, colors_elem['default'])
        else:
            color = colors_elem['default']

        # Mark unique peaks
        for peak in unique_peaks[:15]:
            ax.axvline(x=peak['wavelength'], color=color, alpha=0.4, linewidth=1.5)

            # Annotate strongest peaks
            if peak['ratio'] > 5:
                idx = np.argmin(np.abs(wavelengths - peak['wavelength']))
                ax.annotate(
                    f"{peak['wavelength']:.1f}",
                    xy=(peak['wavelength'], spectrum[idx]),
                    xytext=(0, 10), textcoords='offset points',
                    fontsize=7, ha='center', color=color, rotation=45
                )

        # Title and labels
        if identified:
            title = f"{std_name}: {identified} ({confidence} confidence)"
            title_color = color
        elif confidence == 'NO_SIGNAL':
            title = f"{std_name}: NO SIGNAL DETECTED (blank/control?)"
            title_color = 'gray'
        else:
            title = f"{std_name}: UNIDENTIFIED"
            title_color = 'gray'

        ax.set_title(title, fontsize=12, fontweight='bold', color=title_color)
        ax.set_xlabel('Wavelength (nm)')
        ax.set_ylabel('Intensity')
        ax.grid(True, alpha=0.3)

        # Add info box
        if unique_peaks:
            info_text = f"Unique peaks: {len(unique_peaks)}\nMax ratio: {unique_peaks[0]['ratio']:.1f}x"
        else:
            info_text = "No unique peaks"

        ax.text(0.02, 0.95, info_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle('Element Identification Summary\n(Based on Unique Peak Analysis)',
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {output_path}")
    plt.close()


def plot_spectrum_with_peaks(wavelengths, intensities, peaks=None, title='Spectrum',
                             output_path=None):
    """
    Plot a spectrum with optional peak markers.

    PARAMETERS:
    -----------
    wavelengths : array
        Wavelength values
    intensities : array
        Intensity values
    peaks : list of dict, optional
        Peak information to mark
    title : str
        Plot title
    output_path : str, optional
        Path to save plot (if None, displays interactively)
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(wavelengths, intensities, color='#1f77b4', linewidth=0.5, alpha=0.8)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    if peaks:
        for peak in peaks:
            ax.axvline(x=peak['wavelength'], color='red', alpha=0.4, linewidth=1)

    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Intensity')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_regression_analysis_plot(all_standards_data, identification_results,
                                     unique_peaks_results, output_path='plots/11_regression_analysis.png'):
    """
    Create a regression analysis plot showing that identified elements are
    truly unique to their respective standards.

    For each standard's identified element, this plots the intensity at the
    element's strongest peak wavelength across ALL standards, demonstrating
    that it appears predominantly in only one standard.

    PARAMETERS:
    -----------
    all_standards_data : dict
        Data for all standards (wavelengths, intensities)
    identification_results : dict
        Results from match_unique_peaks_to_elements()
    unique_peaks_results : dict
        Results from find_unique_peaks_per_standard()
    output_path : str
        Path to save the plot
    """
    # Get standards that have identified elements
    identified_standards = []
    for std_name, result in identification_results.items():
        if result.get('identified_element') and result.get('confidence') not in ['NO_SIGNAL', 'NO_MATCHES', 'NO_UNIQUE_PEAKS']:
            identified_standards.append(std_name)

    if not identified_standards:
        print("No elements identified - skipping regression plot")
        return

    n_identified = len(identified_standards)
    all_standards = sorted(all_standards_data.keys())

    # Color scheme for different elements
    colors_elem = {
        'Cr': '#d62728',  # Red for Chromium
        'Pb': '#2ca02c',  # Green for Lead
        'Zn': '#1f77b4',  # Blue for Zinc
        'Cu': '#ff7f0e',  # Orange for Copper
        'Cd': '#9467bd',  # Purple for Cadmium
        'Fe': '#8c564b',  # Brown for Iron
        'Ni': '#e377c2',  # Pink for Nickel
        'default': '#7f7f7f'  # Gray for others
    }

    fig, axes = plt.subplots(1, n_identified, figsize=(6*n_identified, 5))
    if n_identified == 1:
        axes = [axes]

    for i, target_std in enumerate(sorted(identified_standards)):
        ax = axes[i]

        # Get the identified element and its strongest peak
        result = identification_results[target_std]
        element = result['identified_element']
        unique_data = unique_peaks_results[target_std]
        unique_peaks = unique_data.get('unique_peaks', [])

        if not unique_peaks:
            continue

        # Get the strongest unique peak for this element
        strongest_peak = unique_peaks[0]
        peak_wavelength = strongest_peak['wavelength']
        peak_idx = strongest_peak['index']

        # Get intensity at this wavelength for ALL standards
        intensities = []
        std_labels = []

        for std_name in all_standards:
            data = all_standards_data[std_name]
            intensity = data['intensities'][peak_idx]
            intensities.append(intensity)
            std_labels.append(std_name.replace('Standard', ''))

        # Determine color
        elem_base = element.split()[0]
        color = colors_elem.get(elem_base, colors_elem['default'])

        # Create bar plot
        x_pos = np.arange(len(all_standards))
        bars = ax.bar(x_pos, intensities, color=color, alpha=0.7, edgecolor='black')

        # Highlight the target standard
        target_idx = all_standards.index(target_std)
        bars[target_idx].set_alpha(1.0)
        bars[target_idx].set_edgecolor(color)
        bars[target_idx].set_linewidth(2)

        # Add value labels on bars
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
        other_max = max(intensities[j] for j in range(len(intensities)) if j != target_idx)
        if other_max > 0:
            ratio = intensities[target_idx] / other_max
        else:
            ratio = float('inf')

        ax.set_xticks(x_pos)
        ax.set_xticklabels(std_labels)
        ax.set_xlabel('Standard')
        ax.set_ylabel('Intensity')
        ax.set_title(f'{target_std}: {element}\nPeak at {peak_wavelength:.1f} nm ({ratio:.1f}x unique)',
                    fontsize=11, fontweight='bold', color=color)
        ax.grid(True, alpha=0.3, axis='y')

        # Add horizontal line at 0
        ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

    fig.suptitle('Regression Analysis: Element Uniqueness Validation\n'
                 '(Bar height shows peak intensity at element\'s strongest wavelength)',
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Regression plot saved to {output_path}")
    plt.close()
