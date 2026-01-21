"""
Element Matching Module

Functions for matching detected peaks to reference spectral lines
and identifying elements.
"""

import numpy as np


# Target elements for heavy metal analysis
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

# Matrix elements expected in organic/mangrove samples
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


def create_constrained_reference(reference_lines, target_elements=None, include_matrix=True):
    """
    Create a focused reference database with only target elements.

    WHY THIS HELPS:
    ---------------
    Instead of matching against all elements (including neptunium, thorium, etc.),
    we only look for elements that could actually be present. This dramatically
    reduces false positive matches!

    PARAMETERS:
    -----------
    reference_lines : list
        Full reference database
    target_elements : dict or None
        Elements to look for. If None, uses TARGET_ELEMENTS
    include_matrix : bool
        If True, also include common matrix elements

    RETURNS:
    --------
    list : Filtered reference lines
    """
    if target_elements is None:
        target_elements = TARGET_ELEMENTS

    allowed_elements = set(target_elements.keys())

    if include_matrix:
        allowed_elements.update(MATRIX_ELEMENTS.keys())

    constrained_lines = [
        ref for ref in reference_lines
        if ref['element'] in allowed_elements
    ]

    print(f"\nCONSTRAINED SEARCH SPACE:")
    print(f"  - Full database: {len(reference_lines)} lines")
    print(f"  - Constrained to {len(allowed_elements)} elements: {len(constrained_lines)} lines")
    print(f"  - Reduction: {100 * (1 - len(constrained_lines)/len(reference_lines)):.1f}%")
    print(f"  - Target elements: {', '.join(sorted(target_elements.keys()))}")
    if include_matrix:
        print(f"  - Matrix elements: {', '.join(sorted(MATRIX_ELEMENTS.keys()))}")

    return constrained_lines


def match_peaks_to_elements(peak_wavelengths, peak_intensities, reference_lines,
                             tolerance_nm=0.35):
    """
    Match detected peaks to known element spectral lines.

    PARAMETERS:
    -----------
    peak_wavelengths : array
        Detected peak wavelengths
    peak_intensities : array
        Detected peak intensities
    reference_lines : list
        Reference spectral line database
    tolerance_nm : float
        Wavelength matching tolerance (default: 0.35 nm for LIBS)

    RETURNS:
    --------
    matches : list of dict
        Each dict contains peak info and matched elements
    """
    matches = []

    for i, peak_wl in enumerate(peak_wavelengths):
        peak_int = peak_intensities[i]

        candidates = []
        for ref in reference_lines:
            distance = abs(ref['wavelength_nm'] - peak_wl)
            if distance <= tolerance_nm:
                candidates.append({
                    'element': ref['element'],
                    'ref_wavelength_nm': ref['wavelength_nm'],
                    'ref_intensity': ref['intensity'],
                    'distance': distance
                })

        candidates.sort(key=lambda x: x['distance'])

        matches.append({
            'peak_wavelength': peak_wl,
            'peak_intensity': peak_int,
            'candidates': candidates,
            'best_match': candidates[0] if candidates else None
        })

    return matches


def get_element_line_hierarchy(element_name, reference_lines, wavelength_range):
    """
    Get an element's spectral lines ranked by expected intensity.

    PARAMETERS:
    -----------
    element_name : str
        Element name (e.g., "Fe I")
    reference_lines : list
        Reference database
    wavelength_range : tuple
        (min_wavelength, max_wavelength)

    RETURNS:
    --------
    list : Element's lines sorted by intensity (strongest first)
    """
    min_wl, max_wl = wavelength_range

    element_lines = [
        ref for ref in reference_lines
        if ref['element'] == element_name
        and min_wl <= ref['wavelength_nm'] <= max_wl
    ]

    element_lines.sort(key=lambda x: x['intensity'], reverse=True)
    return element_lines
