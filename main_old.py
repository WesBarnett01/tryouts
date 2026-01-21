import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv
from scipy import sparse
from scipy.sparse.linalg import spsolve


# ============================================================================
# ASYMMETRIC LEAST SQUARES (ALS) BASELINE CORRECTION
# ============================================================================

def als_baseline(intensities, lam=1e6, p=0.01, max_iterations=10):
    """
    Asymmetric Least Squares (ALS) baseline correction.

    This is a smarter baseline correction method than polynomial fitting.
    It finds a smooth curve that follows the "bottom" of the spectrum.

    HOW IT WORKS (in plain English):
    --------------------------------
    1. Start with a smooth curve that fits the whole spectrum
    2. Calculate how far each point is from this curve (deviation)
    3. Points ABOVE the curve (peaks) have POSITIVE deviation
    4. Points BELOW the curve (baseline) have NEGATIVE deviation
    5. KEY TRICK: Penalize positive deviations much MORE than negative ones
    6. This forces the curve to "sink down" and hug the baseline, ignoring peaks
    7. Repeat until the curve stabilizes

    PARAMETERS:
    -----------
    intensities : array
        The spectrum data (y-values)

    lam (lambda) : float (default: 1e6)
        Controls smoothness of the baseline.
        - Higher = smoother baseline (less wiggly)
        - Lower = baseline can follow more detail
        - Think of it as "stiffness" of the baseline curve

    p : float (default: 0.01)
        Asymmetry parameter - this is the key to ALS!
        - Controls how much we penalize positive vs negative deviations
        - p = 0.01 means: positive deviations are penalized 99x more than negative
        - Smaller p = baseline sinks lower (more aggressive peak ignoring)
        - Larger p = baseline rises higher

    max_iterations : int (default: 10)
        How many times to repeat the fitting process.
        Usually converges in 5-10 iterations.

    RETURNS:
    --------
    baseline : array
        The estimated baseline curve (same length as input)

    WHY THIS IS BETTER THAN POLYNOMIAL FITTING:
    -------------------------------------------
    - Polynomial: Assumes baseline has a specific mathematical shape
    - ALS: Adapts to whatever shape the baseline actually has
    - ALS automatically ignores peaks without needing to find "baseline points"
    """
    n = len(intensities)
    y = np.asarray(intensities)

    # Create the smoothness matrix (second derivative operator)
    # This encourages the baseline to be smooth (not wiggly)
    # Technical: D is a matrix that computes second differences
    diag = np.ones(n)
    D = sparse.diags([diag, -2*diag, diag], [0, 1, 2], shape=(n-2, n))

    # D.T @ D gives us a matrix that penalizes "wiggliness"
    # lam controls how much we care about smoothness
    H = lam * D.T @ D

    # Initialize weights - start with equal weights for all points
    w = np.ones(n)

    # Iteratively refine the baseline
    for iteration in range(max_iterations):
        # Create diagonal weight matrix
        W = sparse.diags(w, 0)

        # Solve the weighted least squares problem:
        # Find baseline z that minimizes:
        #   sum(w * (y - z)^2) + lam * sum((second_derivative of z)^2)
        #
        # First term: fit the data (weighted)
        # Second term: keep the baseline smooth

        # The solution comes from solving: (W + lam*D'D) z = W y
        # Convert to CSC format for efficient solving
        z = spsolve((W + H).tocsc(), w * y)

        # Update weights based on residuals
        # This is where the ASYMMETRY comes in!
        residuals = y - z

        # w_new[i] = p if residual > 0 (point is ABOVE baseline = probably a peak)
        # w_new[i] = 1-p if residual < 0 (point is BELOW baseline = probably baseline)
        #
        # Since p is small (e.g., 0.01):
        # - Points above baseline get weight 0.01 (almost ignored)
        # - Points below baseline get weight 0.99 (strongly considered)
        w_new = p * (residuals > 0) + (1 - p) * (residuals <= 0)

        # Check for convergence (weights stopped changing)
        if np.allclose(w, w_new, rtol=1e-6):
            break

        w = w_new

    return z


def apply_als_baseline_correction(wavelengths, intensities, lam=1e6, p=0.01):
    """
    Apply ALS baseline correction to a spectrum.

    Returns:
    - corrected: The baseline-corrected spectrum
    - baseline: The estimated baseline curve
    - iterations_info: Dictionary with convergence info
    """
    baseline = als_baseline(intensities, lam=lam, p=p)
    corrected = intensities - baseline

    return corrected, baseline


# ============================================================================
# REFERENCE DATA LOADING
# ============================================================================

def load_reference_spectral_lines(reference_dir):
    """
    Load all known spectral lines from the reference CSV files.

    The reference files contain data about where specific elements emit light.
    Each element has characteristic wavelengths - like a fingerprint!

    Key terms:
    - Spectral line: A specific wavelength where an element emits/absorbs light
    - Angstrom (Å): A unit of length. 1 nanometer (nm) = 10 Angstroms (Å)

    Returns a list of dictionaries, each containing:
    - wavelength_nm: The wavelength in nanometers (to match our spectrometer data)
    - wavelength_angstrom: Original wavelength in Angstroms
    - element: The element name (e.g., "He I", "Na II")
    - intensity: How strong/visible this line typically is
    """
    reference_lines = []
    reference_path = Path(reference_dir)

    # Load all CSV files in the reference directory
    for csv_file in sorted(reference_path.glob('*.csv')):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # Parse the wavelength (in Angstroms)
                    wavelength_angstrom = float(row['Wavelength (Å)'])

                    # Convert Angstroms to nanometers (divide by 10)
                    wavelength_nm = wavelength_angstrom / 10.0

                    # Parse intensity (remove letters like 'P', 'c', etc.)
                    intensity_str = row['Intensity'].split()[0].replace(',', '')
                    # Remove any non-numeric characters
                    intensity_str = ''.join(c for c in intensity_str if c.isdigit())
                    intensity = int(intensity_str) if intensity_str else 0

                    reference_lines.append({
                        'wavelength_nm': wavelength_nm,
                        'wavelength_angstrom': wavelength_angstrom,
                        'element': row['Spectrum'],
                        'intensity': intensity,
                        'reference': row.get('Reference', '')
                    })
                except (ValueError, KeyError):
                    # Skip lines that can't be parsed
                    continue

    print(f"Loaded {len(reference_lines)} reference spectral lines")
    return reference_lines


# ============================================================================
# IMPROVEMENT 1: CONSTRAINED SEARCH SPACE
# ============================================================================

# Define target elements for heavy metal analysis in mangrove/organic samples
TARGET_ELEMENTS = {
    # Heavy metals we're looking for (from your study)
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
    IMPROVEMENT 1: Create a focused reference database with only target elements.

    WHY THIS HELPS:
    ---------------
    Instead of matching against 11,665 lines from ALL elements (including
    neptunium, thorium, etc. that won't be in your samples), we only look
    for elements that could actually be present.

    This DRAMATICALLY reduces false positive matches!

    PARAMETERS:
    -----------
    reference_lines : list
        Full reference database
    target_elements : dict or None
        Elements to look for. If None, uses TARGET_ELEMENTS (heavy metals)
    include_matrix : bool
        If True, also include common matrix elements (C, H, O, N, etc.)

    RETURNS:
    --------
    list : Filtered reference lines containing only target elements
    """
    if target_elements is None:
        target_elements = TARGET_ELEMENTS

    # Build list of element names to keep
    allowed_elements = set(target_elements.keys())

    if include_matrix:
        allowed_elements.update(MATRIX_ELEMENTS.keys())

    # Filter reference lines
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


# ============================================================================
# IMPROVEMENT 4: PEAK SHAPE FILTERING (FWHM VALIDATION)
# ============================================================================

def calculate_fwhm(wavelengths, intensities, peak_idx):
    """
    Calculate Full Width at Half Maximum (FWHM) for a peak.

    FWHM tells us how "wide" a peak is at half its height.
    Real emission lines should have consistent widths based on
    spectrometer resolution (typically 0.1-0.5 nm for LIBS).

    Peaks that are:
    - Too narrow (< 0.05 nm): Probably noise/cosmic rays
    - Too wide (> 2 nm): Probably unresolved multiplets or artifacts

    Returns FWHM in nm, or None if can't be calculated.
    """
    peak_intensity = intensities[peak_idx]
    half_max = peak_intensity / 2

    # Find left side of peak (where intensity drops to half max)
    left_idx = peak_idx
    while left_idx > 0 and intensities[left_idx] > half_max:
        left_idx -= 1

    # Find right side of peak
    right_idx = peak_idx
    while right_idx < len(intensities) - 1 and intensities[right_idx] > half_max:
        right_idx += 1

    # Calculate FWHM
    if left_idx >= 0 and right_idx < len(wavelengths):
        fwhm = wavelengths[right_idx] - wavelengths[left_idx]
        return fwhm

    return None


def find_peaks_with_shape_validation(wavelengths, intensities, threshold_percentile=85,
                                      min_prominence=30, min_fwhm=0.05, max_fwhm=2.0):
    """
    IMPROVEMENT 4: Find peaks with shape validation (FWHM filtering).

    This is an enhanced version of find_peaks that also validates
    peak shapes to filter out noise and artifacts.

    PARAMETERS:
    -----------
    min_fwhm : float
        Minimum acceptable FWHM in nm (default: 0.05)
        Peaks narrower than this are probably noise/cosmic rays
    max_fwhm : float
        Maximum acceptable FWHM in nm (default: 2.0)
        Peaks wider than this are probably artifacts or unresolved multiplets

    RETURNS:
    --------
    peak_wavelengths, peak_intensities, peak_fwhms : arrays
    """
    threshold = np.percentile(intensities, threshold_percentile)

    peak_wavelengths = []
    peak_intensities = []
    peak_fwhms = []
    rejected_peaks = {'too_narrow': 0, 'too_wide': 0, 'low_prominence': 0}

    for i in range(1, len(intensities) - 1):
        # Is this point higher than both neighbors?
        if intensities[i] > intensities[i-1] and intensities[i] > intensities[i+1]:
            if intensities[i] > threshold:
                # Check prominence
                window_start = max(0, i - 10)
                window_end = min(len(intensities), i + 10)
                local_min = np.min(intensities[window_start:window_end])
                prominence = intensities[i] - local_min

                if prominence <= min_prominence:
                    rejected_peaks['low_prominence'] += 1
                    continue

                # Calculate FWHM for shape validation
                fwhm = calculate_fwhm(wavelengths, intensities, i)

                if fwhm is not None:
                    if fwhm < min_fwhm:
                        rejected_peaks['too_narrow'] += 1
                        continue
                    if fwhm > max_fwhm:
                        rejected_peaks['too_wide'] += 1
                        continue

                peak_wavelengths.append(wavelengths[i])
                peak_intensities.append(intensities[i])
                peak_fwhms.append(fwhm if fwhm else 0)

    print(f"\nPEAK DETECTION WITH SHAPE VALIDATION:")
    print(f"  - Peaks found: {len(peak_wavelengths)}")
    print(f"  - Rejected (too narrow, likely noise): {rejected_peaks['too_narrow']}")
    print(f"  - Rejected (too wide, likely artifacts): {rejected_peaks['too_wide']}")
    print(f"  - Rejected (low prominence): {rejected_peaks['low_prominence']}")

    return np.array(peak_wavelengths), np.array(peak_intensities), np.array(peak_fwhms)


# ============================================================================
# IMPROVEMENT 2 & 5: INTENSITY-WEIGHTED MATCHING WITH RATIO VALIDATION
# ============================================================================

def get_element_line_hierarchy(element_name, reference_lines, wavelength_range):
    """
    Get an element's spectral lines ranked by expected intensity.

    This creates a "hierarchy" of lines - if we detect weak lines,
    we MUST also detect the stronger lines for a valid identification.
    """
    min_wl, max_wl = wavelength_range

    element_lines = [
        ref for ref in reference_lines
        if ref['element'] == element_name
        and min_wl <= ref['wavelength_nm'] <= max_wl
    ]

    # Sort by intensity (strongest first)
    element_lines.sort(key=lambda x: x['intensity'], reverse=True)

    return element_lines


def validate_intensity_hierarchy(element_name, detected_peak_wavelengths, reference_lines,
                                  wavelength_range, tolerance_nm=0.2):
    """
    IMPROVEMENT 2: Validate that if we detect weak lines, we also detect stronger ones.

    PHYSICAL PRINCIPLE:
    ------------------
    If an element is present, its STRONGEST emission lines should be the most
    visible. Detecting only weak lines while missing strong lines is physically
    implausible and indicates misidentification.

    RETURNS:
    --------
    dict with:
        - 'is_valid': True if intensity hierarchy is respected
        - 'hierarchy_score': 0-100 score
        - 'detected_lines': Lines we found
        - 'missing_strong_lines': Strong lines we should have seen but didn't
    """
    # Get element's lines sorted by intensity
    element_lines = get_element_line_hierarchy(element_name, reference_lines, wavelength_range)

    if len(element_lines) < 2:
        return {
            'is_valid': False,
            'hierarchy_score': 0,
            'reason': f"Only {len(element_lines)} reference lines available",
            'detected_lines': [],
            'missing_strong_lines': []
        }

    # Check which lines we detected
    detected_lines = []
    for ref_line in element_lines:
        for peak_wl in detected_peak_wavelengths:
            if abs(ref_line['wavelength_nm'] - peak_wl) <= tolerance_nm:
                detected_lines.append(ref_line)
                break

    if len(detected_lines) == 0:
        return {
            'is_valid': False,
            'hierarchy_score': 0,
            'reason': "No lines detected",
            'detected_lines': [],
            'missing_strong_lines': element_lines[:3]  # Top 3 strongest
        }

    # Find the weakest detected line's rank
    detected_ranks = []
    for det_line in detected_lines:
        for rank, ref_line in enumerate(element_lines):
            if det_line['wavelength_nm'] == ref_line['wavelength_nm']:
                detected_ranks.append(rank)
                break

    weakest_detected_rank = max(detected_ranks)
    strongest_detected_rank = min(detected_ranks)

    # Check if we're missing any stronger lines
    missing_strong_lines = []
    for rank, ref_line in enumerate(element_lines):
        if rank < weakest_detected_rank:  # This line is stronger than our weakest detection
            # Check if we detected it
            is_detected = any(
                abs(ref_line['wavelength_nm'] - det['wavelength_nm']) < 0.01
                for det in detected_lines
            )
            if not is_detected:
                missing_strong_lines.append(ref_line)

    # Calculate hierarchy score
    # Perfect: detected all lines stronger than our weakest detection
    # Penalize for each missing strong line
    if weakest_detected_rank > 0:
        expected_detections = weakest_detected_rank + 1
        actual_detections = len(detected_lines)
        hierarchy_score = 100 * actual_detections / expected_detections
    else:
        hierarchy_score = 100  # Only detected the strongest line(s)

    # Penalize for missing strong lines
    hierarchy_score -= 20 * len(missing_strong_lines)
    hierarchy_score = max(0, min(100, hierarchy_score))

    # Validation: if we're missing more than 30% of lines stronger than our weakest, flag it
    is_valid = len(missing_strong_lines) <= 0.3 * (weakest_detected_rank + 1)

    return {
        'is_valid': is_valid,
        'hierarchy_score': hierarchy_score,
        'detected_lines': detected_lines,
        'missing_strong_lines': missing_strong_lines,
        'reason': f"Detected {len(detected_lines)} lines, missing {len(missing_strong_lines)} stronger lines"
    }


# ============================================================================
# IMPROVEMENT 3: MATCH PROBABILITY VS RANDOM CHANCE
# ============================================================================

def calculate_match_probability(element_name, detected_peaks, reference_lines,
                                 wavelength_range, tolerance_nm=0.2):
    """
    IMPROVEMENT 3: Calculate probability that matches are real vs random chance.

    CONCEPT:
    --------
    With a dense reference database, some matches happen by pure chance.
    We calculate:
    - Observed matches: How many of our peaks match this element?
    - Expected random: How many matches would we expect by chance?
    - Z-score: How many standard deviations above chance are we?

    A z-score > 2-3 indicates the matches are statistically significant
    (not just random coincidence).

    RETURNS:
    --------
    dict with probability metrics
    """
    min_wl, max_wl = wavelength_range
    spectrum_width = max_wl - min_wl

    # Count element's lines in our range
    element_lines = [
        ref for ref in reference_lines
        if ref['element'] == element_name
        and min_wl <= ref['wavelength_nm'] <= max_wl
    ]
    num_element_lines = len(element_lines)

    if num_element_lines == 0:
        return {
            'observed_matches': 0,
            'expected_random': 0,
            'z_score': 0,
            'p_significant': False,
            'reason': "No reference lines in range"
        }

    # Count observed matches
    observed_matches = 0
    for ref_line in element_lines:
        for peak_wl in detected_peaks:
            if abs(ref_line['wavelength_nm'] - peak_wl) <= tolerance_nm:
                observed_matches += 1
                break

    # Calculate expected random matches
    # Probability that a random peak matches any element line by chance
    # = (number of element lines) * (2 * tolerance) / (spectrum width)
    match_probability_per_peak = num_element_lines * (2 * tolerance_nm) / spectrum_width
    expected_random = len(detected_peaks) * match_probability_per_peak

    # Standard deviation for binomial distribution
    # std = sqrt(n * p * (1-p))
    std_dev = np.sqrt(len(detected_peaks) * match_probability_per_peak * (1 - match_probability_per_peak))

    # Calculate z-score
    if std_dev > 0:
        z_score = (observed_matches - expected_random) / std_dev
    else:
        z_score = 0 if observed_matches == expected_random else float('inf')

    # Significant if z-score > 2 (roughly 95% confidence)
    is_significant = z_score > 2.0

    return {
        'observed_matches': observed_matches,
        'expected_random': expected_random,
        'z_score': z_score,
        'p_significant': is_significant,
        'std_dev': std_dev,
        'match_probability': match_probability_per_peak,
        'reason': f"Observed {observed_matches} vs expected {expected_random:.1f} random (z={z_score:.2f})"
    }


# ============================================================================
# IMPROVEMENT 6: DIFFERENTIAL ANALYSIS ACROSS STANDARDS
# ============================================================================

def differential_analysis(standards_data, reference_lines, target_wavelengths=None, tolerance_nm=0.35):
    """
    IMPROVEMENT 6: Use differential analysis to identify element-specific peaks.

    CONCEPT:
    --------
    If Standard C is doped with ZnO, then zinc peaks should appear
    STRONGLY in Standard C but WEAKLY (or not at all) in A, B, D.

    Peaks with HIGH VARIANCE across standards = likely from dopant elements
    Peaks with LOW VARIANCE across standards = likely matrix elements (C, H, O)

    This is powerful because it doesn't rely on wavelength matching at all -
    it uses the experimental design directly!

    RETURNS:
    --------
    dict with peak variance analysis and element assignments
    """
    print("\n" + "=" * 80)
    print("DIFFERENTIAL ANALYSIS ACROSS STANDARDS")
    print("=" * 80)

    standard_names = sorted(standards_data.keys())
    first_std = standards_data[standard_names[0]]
    wavelengths = first_std['wavelengths']

    # If no target wavelengths provided, find peaks in each standard
    if target_wavelengths is None:
        # Combine peaks from all standards
        all_peaks = set()
        for std_name, std_data in standards_data.items():
            peaks, _, _ = find_peaks_with_shape_validation(
                std_data['wavelengths'], std_data['intensities'],
                threshold_percentile=80, min_prominence=20
            )
            for p in peaks:
                # Round to avoid duplicates from slight wavelength differences
                all_peaks.add(round(p, 1))
        target_wavelengths = sorted(all_peaks)

    print(f"\nAnalyzing {len(target_wavelengths)} peak positions across {len(standard_names)} standards...")

    # For each peak wavelength, measure intensity across all standards
    peak_analysis = []

    for peak_wl in target_wavelengths:
        intensities_across_standards = []

        for std_name in standard_names:
            std_data = standards_data[std_name]
            wl = std_data['wavelengths']
            ints = std_data['intensities']

            # Find intensity at this wavelength
            mask = np.abs(wl - peak_wl) <= tolerance_nm
            if np.any(mask):
                peak_int = np.max(ints[mask])
            else:
                peak_int = 0
            intensities_across_standards.append(peak_int)

        intensities_array = np.array(intensities_across_standards)

        # Calculate statistics
        mean_int = np.mean(intensities_array)
        std_int = np.std(intensities_array)
        cv = std_int / mean_int if mean_int > 0 else 0  # Coefficient of variation
        max_int = np.max(intensities_array)
        max_std = standard_names[np.argmax(intensities_array)]

        peak_analysis.append({
            'wavelength': peak_wl,
            'intensities': dict(zip(standard_names, intensities_across_standards)),
            'mean': mean_int,
            'std': std_int,
            'cv': cv,  # High CV = varies a lot = likely dopant element
            'max_intensity': max_int,
            'max_in_standard': max_std
        })

    # Sort by coefficient of variation (highest = most variable = most interesting)
    peak_analysis.sort(key=lambda x: x['cv'], reverse=True)

    # Categorize peaks
    high_variance_peaks = [p for p in peak_analysis if p['cv'] > 0.5]  # CV > 50%
    low_variance_peaks = [p for p in peak_analysis if p['cv'] <= 0.5]

    print(f"\nRESULTS:")
    print(f"  - High variance peaks (CV > 50%): {len(high_variance_peaks)} - likely DOPANT elements")
    print(f"  - Low variance peaks (CV <= 50%): {len(low_variance_peaks)} - likely MATRIX elements")

    if high_variance_peaks:
        print(f"\n*** HIGH VARIANCE PEAKS (element-specific) ***")
        print(f"{'Wavelength':<12} {'CV':<8} {'Max In':<12} {'Intensities'}")
        print("-" * 70)
        for p in high_variance_peaks[:15]:
            int_str = ", ".join(f"{p['intensities'][s]:.0f}" for s in standard_names)
            print(f"{p['wavelength']:<12.2f} {p['cv']:.2f}    {p['max_in_standard']:<12} [{int_str}]")

    return {
        'peak_analysis': peak_analysis,
        'high_variance_peaks': high_variance_peaks,
        'low_variance_peaks': low_variance_peaks,
        'standard_names': standard_names
    }


# ============================================================================
# IMPROVEMENT 8: BAYESIAN ELEMENT IDENTIFICATION
# ============================================================================

def bayesian_element_identification(detected_peaks, reference_lines, wavelength_range,
                                     prior_probabilities=None, tolerance_nm=0.2):
    """
    IMPROVEMENT 8: Probabilistic element identification using Bayes' theorem.

    CONCEPT:
    --------
    Instead of binary yes/no decisions, we calculate:

    P(Element | Observed peaks) ∝ P(Observed peaks | Element) × P(Element)

    Where:
    - P(Element) = Prior probability (our expectation before seeing data)
    - P(Observed peaks | Element) = Likelihood (how well does the data fit?)
    - P(Element | Observed peaks) = Posterior (our updated belief)

    PRIORS:
    -------
    - Target heavy metals (Cd, Cu, Zn, etc.): Higher prior (we're looking for them)
    - Matrix elements (C, H, O, N): Medium prior (expected in organic samples)
    - Exotic elements (Np, Th, etc.): Very low prior (extremely unlikely)

    RETURNS:
    --------
    dict with posterior probabilities for each candidate element
    """
    min_wl, max_wl = wavelength_range

    # Default priors based on what we expect in mangrove/organic samples
    if prior_probabilities is None:
        prior_probabilities = {}
        # Target heavy metals - moderate prior (we're looking for them)
        for elem in TARGET_ELEMENTS:
            prior_probabilities[elem] = 0.1

        # Matrix elements - higher prior (definitely present)
        for elem in MATRIX_ELEMENTS:
            prior_probabilities[elem] = 0.3

        # Everything else - very low prior
        default_prior = 0.001

    # Get unique elements in our wavelength range
    elements_in_range = set()
    for ref in reference_lines:
        if min_wl <= ref['wavelength_nm'] <= max_wl:
            elements_in_range.add(ref['element'])

    results = {}

    for element in elements_in_range:
        # Get prior
        prior = prior_probabilities.get(element, 0.001)

        # Calculate likelihood P(observed | element)
        # Based on: wavelength match quality, number of matches, intensity hierarchy

        # Get element's lines
        element_lines = [
            ref for ref in reference_lines
            if ref['element'] == element
            and min_wl <= ref['wavelength_nm'] <= max_wl
        ]

        if len(element_lines) == 0:
            continue

        # Count matches and calculate match quality
        matches = []
        for ref_line in element_lines:
            for peak_wl in detected_peaks:
                distance = abs(ref_line['wavelength_nm'] - peak_wl)
                if distance <= tolerance_nm:
                    # Quality decreases with distance
                    quality = 1 - (distance / tolerance_nm)
                    matches.append({
                        'ref_line': ref_line,
                        'peak_wl': peak_wl,
                        'distance': distance,
                        'quality': quality
                    })
                    break

        if len(matches) == 0:
            likelihood = 0.01  # Very small but not zero
        else:
            # Likelihood based on:
            # 1. Fraction of element's lines that we detected
            coverage = len(matches) / len(element_lines)

            # 2. Average match quality
            avg_quality = np.mean([m['quality'] for m in matches])

            # 3. Bonus for detecting strong lines
            # (sorted by intensity, check if we got top ones)
            element_lines.sort(key=lambda x: x['intensity'], reverse=True)
            top_3_lines = element_lines[:3]
            top_3_detected = sum(1 for line in top_3_lines
                               if any(abs(line['wavelength_nm'] - m['ref_line']['wavelength_nm']) < 0.01
                                     for m in matches))
            strong_line_bonus = top_3_detected / min(3, len(element_lines))

            # Combine into likelihood
            likelihood = coverage * avg_quality * (0.5 + 0.5 * strong_line_bonus)

        # Calculate posterior (unnormalized)
        posterior = likelihood * prior

        results[element] = {
            'prior': prior,
            'likelihood': likelihood,
            'posterior_unnorm': posterior,
            'num_matches': len(matches) if 'matches' in dir() else 0,
            'num_lines': len(element_lines),
            'matches': matches if len(matches) > 0 else []
        }

    # Normalize posteriors
    total_posterior = sum(r['posterior_unnorm'] for r in results.values())
    if total_posterior > 0:
        for elem in results:
            results[elem]['posterior'] = results[elem]['posterior_unnorm'] / total_posterior
    else:
        for elem in results:
            results[elem]['posterior'] = 0

    # Sort by posterior probability
    sorted_results = dict(sorted(results.items(),
                                  key=lambda x: x[1]['posterior'],
                                  reverse=True))

    return sorted_results


# ============================================================================
# MASTER IMPROVED MATCHING FUNCTION
# ============================================================================

def improved_element_identification(wavelengths, intensities, reference_lines,
                                     use_constrained_search=True,
                                     validate_peak_shapes=True,
                                     check_intensity_hierarchy=True,
                                     calculate_probabilities=True,
                                     tolerance_nm=0.2):
    """
    MASTER FUNCTION: Improved element identification combining all improvements.

    This function orchestrates:
    1. Constrained search space (target elements only)
    2. Peak shape validation (FWHM filtering)
    3. Intensity-weighted matching
    4. Match probability vs random chance
    5. Bayesian identification

    RETURNS:
    --------
    dict with comprehensive identification results
    """
    print("\n" + "=" * 80)
    print("IMPROVED ELEMENT IDENTIFICATION")
    print("=" * 80)

    wavelength_range = (wavelengths.min(), wavelengths.max())

    # Step 1: Constrain search space
    if use_constrained_search:
        working_reference = create_constrained_reference(reference_lines)
    else:
        working_reference = reference_lines
        print(f"\nUsing FULL reference database ({len(reference_lines)} lines)")

    # Step 2: Find peaks with shape validation
    if validate_peak_shapes:
        peak_wl, peak_int, peak_fwhm = find_peaks_with_shape_validation(
            wavelengths, intensities,
            threshold_percentile=85,
            min_prominence=30,
            min_fwhm=0.05,
            max_fwhm=2.0
        )
    else:
        peak_wl, peak_int = find_peaks(wavelengths, intensities,
                                        threshold_percentile=85,
                                        min_prominence=30)
        peak_fwhm = np.zeros_like(peak_wl)

    print(f"\nDetected {len(peak_wl)} validated peaks")

    # Step 3: For each target element, perform comprehensive analysis
    results = {}

    target_elements_to_check = list(TARGET_ELEMENTS.keys())
    if use_constrained_search:
        target_elements_to_check.extend(MATRIX_ELEMENTS.keys())

    print(f"\nAnalyzing {len(target_elements_to_check)} candidate elements...")
    print("-" * 80)

    for element in target_elements_to_check:
        element_result = {
            'element': element,
            'description': TARGET_ELEMENTS.get(element, MATRIX_ELEMENTS.get(element, 'Unknown'))
        }

        # 3a: Check intensity hierarchy
        if check_intensity_hierarchy:
            hierarchy = validate_intensity_hierarchy(
                element, peak_wl, working_reference, wavelength_range, tolerance_nm
            )
            element_result['hierarchy'] = hierarchy

        # 3b: Calculate match probability vs chance
        if calculate_probabilities:
            probability = calculate_match_probability(
                element, peak_wl, working_reference, wavelength_range, tolerance_nm
            )
            element_result['probability'] = probability

        # Calculate overall confidence score
        scores = []

        if 'hierarchy' in element_result:
            scores.append(element_result['hierarchy']['hierarchy_score'])

        if 'probability' in element_result:
            # Convert z-score to 0-100 scale
            z = element_result['probability']['z_score']
            z_score_normalized = min(100, max(0, 50 + 25 * z))  # z=2 -> 100
            scores.append(z_score_normalized)

        element_result['confidence_score'] = np.mean(scores) if scores else 0

        # Determine if this element passes validation
        passes_hierarchy = element_result.get('hierarchy', {}).get('is_valid', False)
        passes_probability = element_result.get('probability', {}).get('p_significant', False)

        element_result['passes_validation'] = passes_hierarchy or passes_probability

        results[element] = element_result

    # Step 4: Bayesian identification
    if calculate_probabilities:
        bayesian_results = bayesian_element_identification(
            peak_wl, working_reference, wavelength_range, tolerance_nm=tolerance_nm
        )

        # Add Bayesian posterior to results
        for elem in results:
            if elem in bayesian_results:
                results[elem]['bayesian_posterior'] = bayesian_results[elem]['posterior']
            else:
                results[elem]['bayesian_posterior'] = 0

    # Sort by confidence score
    sorted_results = dict(sorted(results.items(),
                                  key=lambda x: x[1]['confidence_score'],
                                  reverse=True))

    # Print summary
    print("\n" + "=" * 80)
    print("IMPROVED IDENTIFICATION RESULTS")
    print("=" * 80)

    validated = [(e, r) for e, r in sorted_results.items() if r['passes_validation']]
    not_validated = [(e, r) for e, r in sorted_results.items() if not r['passes_validation']]

    if validated:
        print(f"\n*** VALIDATED ELEMENTS ({len(validated)}) ***")
        print(f"{'Element':<10} {'Confidence':<12} {'Z-Score':<10} {'Hierarchy':<12} {'Bayesian'}")
        print("-" * 70)
        for elem, data in validated:
            z_score = data.get('probability', {}).get('z_score', 0)
            hier_score = data.get('hierarchy', {}).get('hierarchy_score', 0)
            bayes = data.get('bayesian_posterior', 0)
            print(f"{elem:<10} {data['confidence_score']:.1f}/100     {z_score:>6.2f}     {hier_score:>6.1f}/100    {bayes:.4f}")
    else:
        print("\n*** NO ELEMENTS PASSED VALIDATION ***")

    print(f"\n*** NOT VALIDATED ({len(not_validated)}) ***")
    for elem, data in not_validated[:10]:
        z_score = data.get('probability', {}).get('z_score', 0)
        print(f"  {elem}: confidence={data['confidence_score']:.1f}, z-score={z_score:.2f}")

    return {
        'peaks': {'wavelengths': peak_wl, 'intensities': peak_int, 'fwhms': peak_fwhm},
        'element_results': sorted_results,
        'validated_elements': [e for e, _ in validated],
        'reference_used': len(working_reference),
        'wavelength_range': wavelength_range
    }


# ============================================================================
# PEAK DETECTION
# ============================================================================

def find_peaks(wavelengths, intensities, threshold_percentile=90, min_prominence=50):
    """
    Find peaks (spikes) in the spectrum data.

    How it works:
    1. A peak is a point higher than its neighbors
    2. We only keep peaks above a certain threshold (to ignore noise)
    3. We also check "prominence" - how much the peak stands out from surroundings

    Key terms:
    - Peak: A local maximum (higher than points on either side)
    - Threshold: Minimum intensity to be considered a real peak (not noise)
    - Prominence: How much the peak "stands out" from nearby values

    Returns lists of peak wavelengths and their intensities.
    """
    # Calculate threshold based on percentile of the data
    threshold = np.percentile(intensities, threshold_percentile)

    peak_wavelengths = []
    peak_intensities = []

    # Look at each point (except first and last)
    for i in range(1, len(intensities) - 1):
        # Is this point higher than both neighbors? (local maximum)
        if intensities[i] > intensities[i-1] and intensities[i] > intensities[i+1]:
            # Is it above our threshold?
            if intensities[i] > threshold:
                # Check prominence: how much does it stand out?
                # Look at nearby region (±10 points)
                window_start = max(0, i - 10)
                window_end = min(len(intensities), i + 10)
                local_min = np.min(intensities[window_start:window_end])
                prominence = intensities[i] - local_min

                if prominence > min_prominence:
                    peak_wavelengths.append(wavelengths[i])
                    peak_intensities.append(intensities[i])

    print(f"Found {len(peak_wavelengths)} significant peaks")
    return np.array(peak_wavelengths), np.array(peak_intensities)


# ============================================================================
# ELEMENT MATCHING (IMPROVED VERSION)
# ============================================================================

def match_peaks_to_elements(peak_wavelengths, peak_intensities, reference_lines,
                             tolerance_nm=0.35):
    """
    Match detected peaks to known element spectral lines.

    IMPROVEMENT #3: Tighter tolerance (0.15 nm instead of 0.5 nm)
    - With 0.5 nm tolerance, almost every peak matches something by chance
    - With 0.15 nm tolerance, matches must be much more precise
    - This dramatically reduces false positives

    How it works:
    1. For each peak we found in our data...
    2. Look through all known reference lines...
    3. Find any reference lines within "tolerance" of our peak wavelength
    4. The closest match is probably the element causing that peak!

    Key terms:
    - Tolerance: How close (in nm) a reference line must be to count as a match
    - Match: When our peak aligns with a known element's spectral line

    Returns a list of matches, each containing peak info and matched element(s).
    """
    matches = []

    for i, peak_wl in enumerate(peak_wavelengths):
        peak_int = peak_intensities[i]

        # Find all reference lines within tolerance of this peak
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

        # Sort candidates by distance (closest first)
        candidates.sort(key=lambda x: x['distance'])

        matches.append({
            'peak_wavelength': peak_wl,
            'peak_intensity': peak_int,
            'candidates': candidates,
            'best_match': candidates[0] if candidates else None
        })

    return matches


def validate_element_by_line_coverage(element_name, matched_peaks, reference_lines,
                                       wavelength_range, all_detected_peaks, tolerance_nm=0.35):
    """
    LIBS-OPTIMIZED VALIDATION: Check what fraction of an element's known lines we detected.

    HOW IT WORKS (in plain English):
    --------------------------------
    For LIBS data, the "intensity pattern" approach doesn't work well because:
    - Reference intensities depend on plasma conditions
    - Line broadening makes exact wavelength matching harder
    - Many elements have similar weak intensity values

    BETTER APPROACH: "Line Coverage"
    If Element X has 16 known spectral lines in our wavelength range,
    and we detect peaks near 15 of them (93.8% coverage), that's very strong
    evidence that Element X is present!

    This function checks:
    1. Get ALL known lines for this element in our wavelength range
    2. Check how many of those lines have a detected peak nearby
    3. Calculate the coverage fraction
    4. High coverage = high confidence the element is present

    WHY THIS WORKS BETTER FOR LIBS:
    - Doesn't rely on intensity values (which vary with plasma conditions)
    - More tolerant of wavelength shifts
    - Works even when all reference intensities are similar
    - A "random" match would only hit a small fraction of lines

    PARAMETERS:
    -----------
    element_name : str
        The element to validate (e.g., "Fe I", "Ca II")
    matched_peaks : list
        List of our detected peaks that matched this element (from initial matching)
    reference_lines : list
        All reference spectral lines
    wavelength_range : tuple
        (min_wavelength, max_wavelength) of our sample data
    all_detected_peaks : array
        ALL detected peak wavelengths (for checking coverage)

    RETURNS:
    --------
    dict with:
        - 'is_valid': True/False - is this element likely present?
        - 'confidence': 0-100 score
        - 'reason': Explanation of the validation result
        - 'lines_matched': Number of reference lines with detected peaks
        - 'lines_total': Total reference lines for this element in range
        - 'coverage': Fraction of lines matched
    """
    min_wl, max_wl = wavelength_range

    # Get ALL reference lines for this element in our wavelength range
    element_ref_lines = [
        ref for ref in reference_lines
        if ref['element'] == element_name
        and min_wl <= ref['wavelength_nm'] <= max_wl
    ]

    total_lines = len(element_ref_lines)

    if total_lines < 2:
        return {
            'is_valid': False,
            'confidence': 0,
            'reason': f"Only {total_lines} reference line(s) for {element_name} in range",
            'lines_matched': 0,
            'lines_total': total_lines,
            'coverage': 0,
            'expected_strong_lines': [],
            'matched_strong_lines': []
        }

    # Count how many of the element's reference lines have a detected peak nearby
    lines_matched = 0
    matched_lines_info = []

    for ref_line in element_ref_lines:
        ref_wl = ref_line['wavelength_nm']
        # Check if ANY detected peak is near this reference line
        for peak_wl in all_detected_peaks:
            if abs(ref_wl - peak_wl) <= tolerance_nm:
                lines_matched += 1
                matched_lines_info.append(ref_line)
                break

    coverage = lines_matched / total_lines

    # Confidence calculation for LIBS:
    # - High coverage (>50%) = strong evidence
    # - Medium coverage (20-50%) with multiple matches = moderate evidence
    # - Low coverage (<20%) = likely random matches

    confidence = 0

    if coverage >= 0.5:
        # Very high coverage - strong evidence
        confidence = 70 + (coverage - 0.5) * 60  # 70-100
    elif coverage >= 0.2:
        # Moderate coverage - needs at least 3 matches
        if lines_matched >= 3:
            confidence = 40 + (coverage - 0.2) * 100  # 40-70
        else:
            confidence = 20 + coverage * 50  # 20-30
    else:
        # Low coverage - probably random
        confidence = coverage * 100  # 0-20

    confidence = min(100, max(0, confidence))

    # Validation criteria:
    # - VALID if coverage >= 25% AND at least 3 lines matched
    # - OR if coverage >= 50% (even with just 2 matches from small set)
    is_valid = (coverage >= 0.25 and lines_matched >= 3) or (coverage >= 0.5 and lines_matched >= 2)

    # Generate explanation
    if is_valid:
        if coverage >= 0.5:
            reason = f"STRONG: {lines_matched}/{total_lines} lines detected ({coverage:.0%} coverage)"
        else:
            reason = f"GOOD: {lines_matched}/{total_lines} lines detected ({coverage:.0%} coverage)"
    elif lines_matched < 3:
        reason = f"Weak: only {lines_matched} lines matched (need 3+)"
    else:
        reason = f"Low coverage: {lines_matched}/{total_lines} ({coverage:.0%})"

    # Also get strongest lines for diagnostic display
    element_ref_lines_sorted = sorted(element_ref_lines, key=lambda x: x['intensity'], reverse=True)
    strongest_lines = element_ref_lines_sorted[:5]

    return {
        'is_valid': is_valid,
        'confidence': confidence,
        'reason': reason,
        'lines_matched': lines_matched,
        'lines_total': total_lines,
        'coverage': coverage,
        'expected_strong_lines': strongest_lines,
        'matched_strong_lines': matched_lines_info[:5]  # First 5 matched
    }


def cross_validate_across_regions(wavelengths, intensities, reference_lines,
                                   num_regions=3, tolerance_nm=0.35):
    """
    CROSS-VALIDATION: Run element identification separately on independent spectral regions.

    WHY THIS HELPS (in plain English):
    -----------------------------------
    If Element X is truly present, it should show up in MULTIPLE regions of the spectrum.
    Most elements have spectral lines spread across different wavelength ranges.

    - If the 200-400 nm region identifies "Copper" but 400-600 nm identifies "Zinc",
      something is wrong - we're probably just matching noise
    - If both regions consistently identify "Iron", that's much stronger evidence!

    HOW IT WORKS:
    -------------
    1. Split the spectrum into N independent regions (e.g., 200-400, 400-600, 600-800 nm)
    2. For each region separately:
       - Find peaks in that region only
       - Match peaks to reference lines
       - Identify candidate elements
    3. Compare results across regions:
       - Elements appearing in MULTIPLE regions = HIGH confidence
       - Elements appearing in ONLY ONE region = LOW confidence (flag as suspicious)

    PARAMETERS:
    -----------
    wavelengths : array
        Full spectrum wavelengths
    intensities : array
        Baseline-corrected intensities
    reference_lines : list
        Reference spectral line database
    num_regions : int
        Number of regions to split into (default: 3)
    tolerance_nm : float
        Wavelength matching tolerance (default: 0.35 for LIBS)

    RETURNS:
    --------
    dict with:
        - 'regions': List of dicts, each with region info and detected elements
        - 'consistent_elements': Elements found in 2+ regions (HIGH confidence)
        - 'inconsistent_elements': Elements found in only 1 region (FLAG)
        - 'element_region_counts': Dict of element -> number of regions it appeared in
    """
    print("\n" + "=" * 80)
    print("CROSS-VALIDATION ACROSS SPECTRAL REGIONS")
    print("=" * 80)

    # Calculate region boundaries
    wl_min, wl_max = wavelengths.min(), wavelengths.max()
    region_width = (wl_max - wl_min) / num_regions

    print(f"\nSpectrum range: {wl_min:.1f} - {wl_max:.1f} nm")
    print(f"Splitting into {num_regions} regions of ~{region_width:.1f} nm each")

    regions_results = []
    element_region_counts = {}  # Track which elements appear in how many regions

    # Analyze each region independently
    for i in range(num_regions):
        region_start = wl_min + i * region_width
        region_end = wl_min + (i + 1) * region_width

        # Add small overlap at boundaries to avoid missing peaks
        if i < num_regions - 1:
            region_end += 0.5  # 0.5 nm overlap

        print(f"\n--- REGION {i+1}: {region_start:.1f} - {region_end:.1f} nm ---")

        # Extract data for this region
        mask = (wavelengths >= region_start) & (wavelengths <= region_end)
        region_wavelengths = wavelengths[mask]
        region_intensities = intensities[mask]

        if len(region_wavelengths) < 10:
            print(f"  Skipping: too few data points ({len(region_wavelengths)})")
            continue

        # Find peaks in this region
        region_peak_wl, region_peak_int = find_peaks(
            region_wavelengths, region_intensities,
            threshold_percentile=85,
            min_prominence=30
        )

        if len(region_peak_wl) == 0:
            print(f"  No peaks found in this region")
            regions_results.append({
                'region_id': i + 1,
                'range': (region_start, region_end),
                'num_peaks': 0,
                'elements': {}
            })
            continue

        # Filter reference lines to this region only
        region_ref_lines = [
            ref for ref in reference_lines
            if region_start <= ref['wavelength_nm'] <= region_end
        ]

        # Match peaks to elements in this region
        region_matches = match_peaks_to_elements(
            region_peak_wl, region_peak_int, region_ref_lines,
            tolerance_nm=tolerance_nm
        )

        # Count elements found in this region
        region_elements = {}
        for match in region_matches:
            if match['best_match']:
                element = match['best_match']['element']
                if element not in region_elements:
                    region_elements[element] = {
                        'count': 0,
                        'wavelengths': [],
                        'intensities': []
                    }
                region_elements[element]['count'] += 1
                region_elements[element]['wavelengths'].append(match['peak_wavelength'])
                region_elements[element]['intensities'].append(match['peak_intensity'])

        # Track which elements appear in which regions
        for element in region_elements:
            if element not in element_region_counts:
                element_region_counts[element] = {'count': 0, 'regions': []}
            element_region_counts[element]['count'] += 1
            element_region_counts[element]['regions'].append(i + 1)

        # Store results for this region
        regions_results.append({
            'region_id': i + 1,
            'range': (region_start, region_end),
            'num_peaks': len(region_peak_wl),
            'elements': region_elements
        })

        # Print summary for this region
        print(f"  Peaks found: {len(region_peak_wl)}")
        if region_elements:
            top_elements = sorted(region_elements.items(),
                                  key=lambda x: x[1]['count'], reverse=True)[:5]
            print(f"  Top elements in this region:")
            for elem, data in top_elements:
                print(f"    - {elem}: {data['count']} peaks at {', '.join(f'{wl:.1f}' for wl in data['wavelengths'][:3])} nm")

    # Analyze consistency across regions
    print("\n" + "=" * 80)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 80)

    # Separate consistent vs inconsistent elements
    consistent_elements = {}
    inconsistent_elements = {}

    for element, data in element_region_counts.items():
        if data['count'] >= 2:
            # Element found in 2+ regions - consistent!
            consistent_elements[element] = data
        else:
            # Element found in only 1 region - inconsistent/suspicious
            inconsistent_elements[element] = data

    # Print results
    if consistent_elements:
        print(f"\n*** CONSISTENT ELEMENTS (found in 2+ regions) ***")
        print(f"  These are HIGH CONFIDENCE candidates!")
        print(f"{'Element':<15} {'Regions':<20} {'Confidence Boost'}")
        print("-" * 55)

        for element, data in sorted(consistent_elements.items(),
                                     key=lambda x: x[1]['count'], reverse=True):
            regions_str = ", ".join(str(r) for r in data['regions'])
            confidence = "HIGH" if data['count'] >= 3 else "MEDIUM-HIGH"
            print(f"{element:<15} Regions {regions_str:<12} {confidence}")
    else:
        print(f"\n*** NO CONSISTENT ELEMENTS ***")
        print("  No element was found in multiple spectral regions.")
        print("  This could indicate:")
        print("    - Very low concentrations")
        print("    - Calibration issues")
        print("    - Matching algorithm problems")

    if inconsistent_elements:
        print(f"\n*** INCONSISTENT ELEMENTS (found in only 1 region) ***")
        print(f"  These are likely FALSE POSITIVES!")
        print(f"{'Element':<15} {'Region':<15} {'Assessment'}")
        print("-" * 50)

        # Only show first 15 to avoid clutter
        for element, data in list(sorted(inconsistent_elements.items(),
                                          key=lambda x: x[1]['count'], reverse=True))[:15]:
            region_str = f"Region {data['regions'][0]} only"
            print(f"{element:<15} {region_str:<15} LOW CONFIDENCE - flag as suspicious")

        if len(inconsistent_elements) > 15:
            print(f"  ... and {len(inconsistent_elements) - 15} more inconsistent elements")

    # Summary statistics
    print(f"\n" + "-" * 50)
    print(f"CROSS-VALIDATION SUMMARY:")
    print(f"  - Total unique elements detected: {len(element_region_counts)}")
    print(f"  - Consistent (2+ regions): {len(consistent_elements)} - TRUST THESE")
    print(f"  - Inconsistent (1 region): {len(inconsistent_elements)} - SUSPECT THESE")

    return {
        'regions': regions_results,
        'consistent_elements': consistent_elements,
        'inconsistent_elements': inconsistent_elements,
        'element_region_counts': element_region_counts
    }


def regression_analysis_validation(standards_data, reference_lines, candidate_elements,
                                    concentrations=None, tolerance_nm=0.35):
    """
    REGRESSION ANALYSIS VALIDATION: Check if peak intensity correlates with concentration.

    WHY THIS HELPS (in plain English):
    -----------------------------------
    If Element X is truly present in your samples, AND your samples have different
    concentrations of that element, then:
    - Higher concentration → Higher peak intensity
    - Lower concentration → Lower peak intensity

    This should create a LINEAR relationship (a straight line when plotted).

    If you plot concentration vs. peak intensity and get:
    - A strong linear fit (R² > 0.9) → GOOD! Probably correct identification
    - A weak fit (R² < 0.7) → SUSPICIOUS! Might be wrong element/peak
    - No relationship at all → WRONG! Definitely misidentified

    HOW IT WORKS:
    -------------
    1. For each candidate element, find its strongest spectral line
    2. Measure the peak intensity at that wavelength in EACH standard
    3. Plot concentration vs. intensity
    4. Calculate R² (how well a straight line fits the data)
    5. High R² = element likely present; Low R² = probably false positive

    PARAMETERS:
    -----------
    standards_data : dict
        Dictionary with standard names as keys, each containing:
        - 'wavelengths': array of wavelengths
        - 'intensities': baseline-corrected intensities
        - 'concentration': (optional) known concentration value
    reference_lines : list
        Reference spectral line database
    candidate_elements : list
        List of element names to validate (e.g., ['Fe I', 'Cu I', 'Zn I'])
    concentrations : dict (optional)
        Dictionary mapping standard names to concentration values
        If not provided, assumes alphabetical order = increasing concentration
    tolerance_nm : float
        How close a peak must be to the reference line (default: 0.35 nm)

    RETURNS:
    --------
    dict with:
        - 'element_results': Dict of element -> regression analysis results
        - 'validated_elements': Elements with R² > 0.9 (HIGH confidence)
        - 'suspicious_elements': Elements with R² 0.7-0.9 (MEDIUM confidence)
        - 'rejected_elements': Elements with R² < 0.7 (likely FALSE POSITIVE)
    """
    print("\n" + "=" * 80)
    print("REGRESSION ANALYSIS VALIDATION")
    print("=" * 80)
    print("\nChecking if peak intensity correlates with sample concentration...")
    print("  - Strong correlation (R² > 0.9) = CORRECT identification")
    print("  - Weak correlation (R² < 0.7) = Likely MISIDENTIFICATION")
    print("-" * 80)

    # Get list of standards
    standard_names = sorted(standards_data.keys())
    num_standards = len(standard_names)

    if num_standards < 3:
        print(f"\nWARNING: Only {num_standards} standards available.")
        print("  Need at least 3 standards for meaningful regression analysis.")
        return {
            'element_results': {},
            'validated_elements': [],
            'suspicious_elements': [],
            'rejected_elements': [],
            'error': 'Insufficient standards for regression'
        }

    # Set up concentrations
    # If not provided, assume alphabetical order = increasing concentration (1, 2, 3, ...)
    if concentrations is None:
        print(f"\nNo concentration values provided.")
        print(f"  Assuming alphabetical order = increasing concentration:")
        concentrations = {}
        for i, name in enumerate(standard_names):
            concentrations[name] = i + 1  # 1, 2, 3, ...
            print(f"    {name}: concentration = {i + 1} (arbitrary units)")
    else:
        print(f"\nUsing provided concentration values:")
        for name in standard_names:
            print(f"    {name}: concentration = {concentrations.get(name, 'N/A')}")

    # Get concentration values in order
    conc_values = np.array([concentrations[name] for name in standard_names])

    print(f"\nAnalyzing {len(candidate_elements)} candidate element(s)...")
    print("-" * 80)

    element_results = {}
    validated_elements = []
    suspicious_elements = []
    rejected_elements = []

    for element in candidate_elements:
        # Find the STRONGEST reference line for this element in our wavelength range
        # (Use the first standard to determine wavelength range)
        first_std = standards_data[standard_names[0]]
        wl_min, wl_max = first_std['wavelengths'].min(), first_std['wavelengths'].max()

        element_ref_lines = [
            ref for ref in reference_lines
            if ref['element'] == element
            and wl_min <= ref['wavelength_nm'] <= wl_max
        ]

        if not element_ref_lines:
            print(f"\n{element}: No reference lines in wavelength range - SKIPPED")
            continue

        # Sort by intensity to find strongest lines
        element_ref_lines.sort(key=lambda x: x['intensity'], reverse=True)
        strongest_line = element_ref_lines[0]
        target_wavelength = strongest_line['wavelength_nm']

        print(f"\n>>> {element} <<<")
        print(f"    Target wavelength: {target_wavelength:.2f} nm (reference intensity: {strongest_line['intensity']})")

        # Measure peak intensity at this wavelength in each standard
        intensities = []
        found_peaks = []

        for std_name in standard_names:
            std_data = standards_data[std_name]
            wavelengths = std_data['wavelengths']
            spectrum = std_data['intensities']

            # Find the intensity at/near the target wavelength
            # Look for a peak within tolerance
            mask = np.abs(wavelengths - target_wavelength) <= tolerance_nm
            if np.any(mask):
                # Find maximum intensity in this region (the peak)
                region_intensities = spectrum[mask]
                peak_intensity = np.max(region_intensities)

                # Also record the actual wavelength of the peak
                peak_idx = np.argmax(region_intensities)
                region_wavelengths = wavelengths[mask]
                peak_wavelength = region_wavelengths[peak_idx]

                intensities.append(peak_intensity)
                found_peaks.append({
                    'standard': std_name,
                    'wavelength': peak_wavelength,
                    'intensity': peak_intensity
                })
            else:
                # No data at this wavelength - use 0 or interpolate
                intensities.append(0)
                found_peaks.append({
                    'standard': std_name,
                    'wavelength': None,
                    'intensity': 0
                })

        intensities = np.array(intensities)

        # Perform linear regression: concentration vs intensity
        # Using simple least squares: y = mx + b
        if np.std(intensities) > 0:  # Avoid division by zero
            # Calculate correlation coefficient (R) and R²
            correlation = np.corrcoef(conc_values, intensities)[0, 1]
            r_squared = correlation ** 2

            # Calculate slope and intercept
            slope, intercept = np.polyfit(conc_values, intensities, 1)

            # Predicted values and residuals
            predicted = slope * conc_values + intercept
            residuals = intensities - predicted
            rmse = np.sqrt(np.mean(residuals ** 2))
        else:
            # All intensities are the same (or zero) - no relationship
            correlation = 0
            r_squared = 0
            slope = 0
            intercept = np.mean(intensities)
            rmse = 0

        # Store results
        result = {
            'target_wavelength': target_wavelength,
            'ref_intensity': strongest_line['intensity'],
            'concentrations': conc_values.tolist(),
            'intensities': intensities.tolist(),
            'found_peaks': found_peaks,
            'r_squared': r_squared,
            'correlation': correlation,
            'slope': slope,
            'intercept': intercept,
            'rmse': rmse
        }
        element_results[element] = result

        # Print results for this element
        print(f"    Measured intensities across standards:")
        for fp in found_peaks:
            wl_str = f"{fp['wavelength']:.2f} nm" if fp['wavelength'] else "not found"
            print(f"      {fp['standard']}: intensity = {fp['intensity']:.1f} at {wl_str}")

        print(f"\n    Linear Regression Results:")
        print(f"      R² = {r_squared:.4f}")
        print(f"      Correlation = {correlation:.4f}")
        print(f"      Slope = {slope:.2f} (intensity per unit concentration)")

        # Categorize based on R²
        if r_squared >= 0.9:
            assessment = "VALIDATED - Strong linear relationship!"
            validated_elements.append(element)
        elif r_squared >= 0.7:
            assessment = "SUSPICIOUS - Moderate correlation, needs review"
            suspicious_elements.append(element)
        else:
            assessment = "REJECTED - Weak/no correlation, likely false positive"
            rejected_elements.append(element)

        print(f"      Assessment: {assessment}")

        # Additional diagnostic: check if slope is positive (higher conc = higher intensity)
        if slope < 0 and r_squared > 0.5:
            print(f"      WARNING: Negative slope! Intensity DECREASES with concentration.")
            print(f"               This is unusual - check for interference or matrix effects.")

    # Summary
    print("\n" + "=" * 80)
    print("REGRESSION ANALYSIS SUMMARY")
    print("=" * 80)

    if validated_elements:
        print(f"\n*** VALIDATED (R² ≥ 0.9) - High confidence ***")
        for elem in validated_elements:
            r2 = element_results[elem]['r_squared']
            print(f"    {elem}: R² = {r2:.4f}")
    else:
        print(f"\n*** No elements passed regression validation (R² ≥ 0.9) ***")

    if suspicious_elements:
        print(f"\n*** SUSPICIOUS (0.7 ≤ R² < 0.9) - Needs review ***")
        for elem in suspicious_elements:
            r2 = element_results[elem]['r_squared']
            print(f"    {elem}: R² = {r2:.4f}")

    if rejected_elements:
        print(f"\n*** REJECTED (R² < 0.7) - Likely false positives ***")
        for elem in rejected_elements:
            r2 = element_results[elem]['r_squared']
            print(f"    {elem}: R² = {r2:.4f}")

    return {
        'element_results': element_results,
        'validated_elements': validated_elements,
        'suspicious_elements': suspicious_elements,
        'rejected_elements': rejected_elements,
        'concentrations_used': concentrations
    }


def summarize_elements(matches, reference_lines=None, wavelength_range=None, all_peak_wavelengths=None):
    """
    Summarize which elements were found and how confident we are.

    LIBS-OPTIMIZED VERSION: Uses line coverage validation!

    Groups all matches by element and counts how many peaks matched each one.
    Then validates each element by checking what fraction of its known lines we detected.

    Returns a dictionary with element counts and validation details.
    """
    element_counts = {}

    for match in matches:
        if match['best_match']:
            element = match['best_match']['element']
            if element not in element_counts:
                element_counts[element] = {
                    'count': 0,
                    'total_intensity': 0,
                    'wavelengths': [],
                    'matched_peaks': []
                }
            element_counts[element]['count'] += 1
            element_counts[element]['total_intensity'] += match['peak_intensity']
            element_counts[element]['wavelengths'].append(match['peak_wavelength'])
            element_counts[element]['matched_peaks'].append({
                'peak_wavelength': match['peak_wavelength'],
                'peak_intensity': match['peak_intensity'],
                'ref_wavelength': match['best_match']['ref_wavelength_nm'],
                'ref_intensity': match['best_match']['ref_intensity']
            })

    # LIBS-OPTIMIZED: Validate each element using LINE COVERAGE
    # (What fraction of the element's known lines did we detect?)
    if reference_lines and wavelength_range and all_peak_wavelengths is not None:
        for element, data in element_counts.items():
            validation = validate_element_by_line_coverage(
                element,
                data['matched_peaks'],
                reference_lines,
                wavelength_range,
                all_peak_wavelengths  # Pass all detected peaks for coverage calculation
            )
            data['validation'] = validation
            data['is_valid'] = validation['is_valid']
            data['pattern_confidence'] = validation['confidence']
            data['coverage'] = validation.get('coverage', 0)
            data['lines_matched'] = validation.get('lines_matched', 0)
            data['lines_total'] = validation.get('lines_total', 0)

    # Sort by confidence (highest first), then by count
    sorted_elements = sorted(element_counts.items(),
                            key=lambda x: (x[1].get('pattern_confidence', 0), x[1]['count']),
                            reverse=True)

    return dict(sorted_elements)


def find_baseline_points(wavelengths, intensities, num_segments=20):
    """
    Find points that are likely NOT peaks (i.e., baseline points).

    How it works:
    1. Divide the spectrum into segments
    2. In each segment, find the point with the LOWEST intensity
    3. These low points are probably baseline, not peaks

    Returns the wavelengths and intensities of these baseline points.
    """
    segment_size = len(wavelengths) // num_segments
    baseline_wavelengths = []
    baseline_intensities = []

    for i in range(num_segments):
        start = i * segment_size
        end = start + segment_size if i < num_segments - 1 else len(wavelengths)

        # Find the minimum intensity in this segment
        segment_intensities = intensities[start:end]
        min_idx = np.argmin(segment_intensities)

        baseline_wavelengths.append(wavelengths[start + min_idx])
        baseline_intensities.append(intensities[start + min_idx])

    return np.array(baseline_wavelengths), np.array(baseline_intensities)


def fit_baseline_polynomial(wavelengths, intensities, max_degree=10, tolerance=0.05):
    """
    Find the lowest degree polynomial that fits the baseline well.

    How it works:
    1. First, find points that are likely baseline (not peaks)
    2. Try fitting polynomials starting from degree 1 (a line)
    3. Keep increasing the degree until the fit is "good enough"
    4. "Good enough" means adding more complexity doesn't help much

    Key terms:
    - Polynomial: A mathematical curve like y = ax + b (degree 1) or y = ax² + bx + c (degree 2)
    - Degree: How "curvy" the polynomial can be. Higher = more wiggly
    - R² (R-squared): How well the curve fits the data (1.0 = perfect, 0 = terrible)

    Returns the polynomial coefficients and the degree used.
    """
    # Step 1: Find baseline points (low points in each region)
    base_wl, base_int = find_baseline_points(wavelengths, intensities)

    best_degree = 1
    best_coeffs = None
    prev_r_squared = 0

    # Step 2: Try polynomials from degree 1 up to max_degree
    for degree in range(1, max_degree + 1):
        # Fit a polynomial of this degree to the baseline points
        coeffs = np.polyfit(base_wl, base_int, degree)

        # Calculate how well it fits (R² value)
        fitted_values = np.polyval(coeffs, base_wl)
        ss_res = np.sum((base_int - fitted_values) ** 2)  # Sum of squared residuals
        ss_tot = np.sum((base_int - np.mean(base_int)) ** 2)  # Total sum of squares
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Step 3: Check if this degree is "good enough"
        # If adding another degree doesn't improve R² much, stop
        improvement = r_squared - prev_r_squared

        if r_squared > 0.95 or (degree > 2 and improvement < tolerance):
            best_degree = degree
            best_coeffs = coeffs
            break

        best_degree = degree
        best_coeffs = coeffs
        prev_r_squared = r_squared

    return best_coeffs, best_degree


def apply_baseline_correction(wavelengths, intensities):
    """
    Remove the baseline curve from the spectrum.

    This makes peaks stand out more clearly by:
    1. Finding the underlying "background curve"
    2. Subtracting it from the original data

    Returns: corrected intensities, baseline curve, and polynomial degree used
    """
    coeffs, degree = fit_baseline_polynomial(wavelengths, intensities)

    # Calculate the baseline at every wavelength point
    baseline = np.polyval(coeffs, wavelengths)

    # Subtract the baseline from the original data
    corrected = intensities - baseline

    return corrected, baseline, degree


def parse_spectral_file(filepath):
    """Parse a spectrometer data file and return wavelengths and intensities."""
    wavelengths = []
    intensities = []
    in_data_section = False

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if '>>>>>Begin Spectral Data<<<<<' in line:
                in_data_section = True
                continue
            if in_data_section and line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    wavelengths.append(float(parts[0]))
                    intensities.append(float(parts[1]))

    return np.array(wavelengths), np.array(intensities)


def load_standard_data(standard_dir):
    """Load all spectral files from a standard directory and compute mean."""
    sample_dir = None
    bg_dir = standard_dir / 'BG'

    # Find the sample data directory (not BG)
    for subdir in standard_dir.iterdir():
        if subdir.is_dir() and subdir.name != 'BG':
            sample_dir = subdir
            break

    if sample_dir is None:
        return None, None, None

    # Load sample data
    sample_files = sorted(sample_dir.glob('*.txt'))
    all_sample_intensities = []
    wavelengths = None

    for f in sample_files:
        wl, intensity = parse_spectral_file(f)
        if wavelengths is None:
            wavelengths = wl
        all_sample_intensities.append(intensity)

    # Load background data
    bg_files = sorted(bg_dir.glob('*.txt'))
    all_bg_intensities = []

    for f in bg_files:
        _, intensity = parse_spectral_file(f)
        all_bg_intensities.append(intensity)

    mean_sample = np.mean(all_sample_intensities, axis=0)
    mean_bg = np.mean(all_bg_intensities, axis=0)

    return wavelengths, mean_sample, mean_bg


def analyze_single_standard(standard_name, data_dir, reference_lines, save_plot=True):
    """
    Analyze a single standard and return results.

    This function performs the complete analysis pipeline on one standard:
    1. Load and preprocess data
    2. Run improved element identification
    3. Generate identification plot

    Returns dict with all analysis results.
    """
    print("\n" + "=" * 80)
    print(f"ANALYZING {standard_name.upper()}")
    print("=" * 80)

    # Load data
    standard_path = data_dir / standard_name
    wavelengths, mean_sample, mean_bg = load_standard_data(standard_path)

    if wavelengths is None:
        print(f"Could not load {standard_name} data")
        return None

    # Background subtraction
    bg_subtracted = mean_sample - mean_bg

    # ALS baseline correction
    print(f"\nApplying ALS baseline correction to {standard_name}...")
    baseline_corrected, baseline_curve = apply_als_baseline_correction(
        wavelengths, bg_subtracted,
        lam=1e7, p=0.001
    )

    # Run improved element identification
    improved_results = improved_element_identification(
        wavelengths, baseline_corrected, reference_lines,
        use_constrained_search=True,
        validate_peak_shapes=True,
        check_intensity_hierarchy=True,
        calculate_probabilities=True,
        tolerance_nm=0.2
    )

    # Generate plot for this standard
    if save_plot:
        fig, ax = plt.subplots(figsize=(14, 8))

        ax.plot(wavelengths, baseline_corrected, color='#1f77b4', linewidth=0.5, alpha=0.7,
                label='Baseline-corrected spectrum')
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        # Get validated elements
        validated = improved_results.get('validated_elements', [])
        elem_results = improved_results.get('element_results', {})

        # Color scheme for elements
        colors = ['#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2']

        # Mark peaks for validated elements
        peaks_data = improved_results.get('peaks', {})
        peak_wavelengths = peaks_data.get('wavelengths', np.array([]))

        labeled_positions = []  # Track label positions to avoid overlap

        for i, elem in enumerate(validated[:6]):
            color = colors[i % len(colors)]
            elem_data = elem_results.get(elem, {})
            hierarchy = elem_data.get('hierarchy', {})
            detected_lines = hierarchy.get('detected_lines', [])

            for line in detected_lines:
                ref_wl = line['wavelength_nm']
                # Find actual peak near this reference
                for pw in peak_wavelengths:
                    if abs(pw - ref_wl) < 0.3:
                        ax.axvline(x=pw, color=color, alpha=0.6, linewidth=2)

                        # Get intensity at this wavelength
                        idx = np.argmin(np.abs(wavelengths - pw))
                        intensity = baseline_corrected[idx]

                        # Check if we need to offset label to avoid overlap
                        y_offset = 15
                        for lp in labeled_positions:
                            if abs(lp[0] - pw) < 15:
                                y_offset += 20

                        ax.annotate(
                            elem,
                            xy=(pw, intensity),
                            xytext=(0, y_offset), textcoords='offset points',
                            fontsize=9, color=color, fontweight='bold',
                            ha='center', rotation=45
                        )
                        labeled_positions.append((pw, intensity))
                        break

        # Also mark peaks from non-validated but high-scoring elements
        not_validated_high = [(e, d) for e, d in elem_results.items()
                             if not d.get('passes_validation', False)
                             and d.get('confidence_score', 0) > 30][:3]

        for elem, data in not_validated_high:
            hierarchy = data.get('hierarchy', {})
            detected_lines = hierarchy.get('detected_lines', [])
            for line in detected_lines[:2]:  # Only first 2 lines
                ref_wl = line['wavelength_nm']
                for pw in peak_wavelengths:
                    if abs(pw - ref_wl) < 0.3:
                        ax.axvline(x=pw, color='gray', alpha=0.3, linewidth=1, linestyle='--')
                        break

        # Create legend
        legend_elements = []
        for i, elem in enumerate(validated[:6]):
            z_score = elem_results.get(elem, {}).get('probability', {}).get('z_score', 0)
            legend_elements.append(
                plt.Line2D([0], [0], color=colors[i % len(colors)], linewidth=3,
                          label=f"{elem} (z={z_score:.1f})")
            )

        if legend_elements:
            ax.legend(handles=legend_elements, loc='upper right',
                     title='Validated Elements', fontsize=9)

        # Add text box with summary
        n_peaks = len(peak_wavelengths)
        n_validated = len(validated)

        summary_text = f"Peaks detected: {n_peaks}\nValidated elements: {n_validated}"
        if validated:
            summary_text += f"\nTop: {', '.join(validated[:3])}"

        ax.text(0.02, 0.98, summary_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_xlabel('Wavelength (nm)', fontsize=12)
        ax.set_ylabel('Intensity (Baseline Corrected)', fontsize=12)
        ax.set_title(f'{standard_name} - Element Identification\n(Constrained Search + Statistical Validation)',
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_filename = f'plots/standard_{standard_name[-1].lower()}_identification.png'
        plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {plot_filename}")
        plt.close()

    return {
        'standard_name': standard_name,
        'wavelengths': wavelengths,
        'baseline_corrected': baseline_corrected,
        'improved_results': improved_results,
        'validated_elements': improved_results.get('validated_elements', [])
    }


# ============================================================================
# NEW VALIDATION APPROACH: UNIQUE PEAK ANALYSIS
# ============================================================================

def find_unique_peaks_per_standard(all_standards_data, prominence_threshold=10, ratio_threshold=2.0,
                                    min_intensity=20):
    """
    NEW VALIDATION APPROACH: Find peaks that are UNIQUE to each standard.

    KEY INSIGHT:
    ------------
    Each standard is doped with a DIFFERENT element. Therefore, the doped element's
    peaks should appear MUCH STRONGER in that standard compared to others.

    This approach does NOT assume any concentration ordering (A < B < C < D).
    Instead, it finds peaks that are at least `ratio_threshold` times stronger
    in one standard compared to all others.

    PARAMETERS:
    -----------
    all_standards_data : dict
        Dictionary with standard names as keys, containing wavelengths and corrected intensities
    prominence_threshold : float
        Minimum prominence for peak detection (default: 10)
    ratio_threshold : float
        How many times stronger a peak must be vs other standards (default: 2.0x)
    min_intensity : float
        Minimum absolute intensity for a peak (default: 20)

    RETURNS:
    --------
    dict with unique peaks for each standard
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

        # Find peaks in target standard (lower threshold for sensitivity)
        threshold = np.percentile(target_spectrum, 85)
        peaks_idx = []

        for i in range(5, len(target_spectrum) - 5):
            if target_spectrum[i] > target_spectrum[i-1] and target_spectrum[i] > target_spectrum[i+1]:
                if target_spectrum[i] > threshold:
                    local_min = min(target_spectrum[max(0, i-10):i+10])
                    prominence = target_spectrum[i] - local_min
                    if prominence > prominence_threshold:
                        peaks_idx.append(i)

        # Find UNIQUE peaks (much stronger in this standard)
        unique_peaks = []
        for idx in peaks_idx:
            target_intensity = target_spectrum[idx]
            peak_wl = wavelengths[idx]

            # Get max intensity at this wavelength in other standards
            other_max = max(spec[idx] for spec in other_spectra)

            # Calculate ratio
            if other_max > 1:  # Avoid division by very small numbers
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
    Match unique peaks to reference elements and determine the dominant element
    for each standard.

    VALIDATION CRITERIA:
    -------------------
    An element is considered CONFIRMED if:
    1. Multiple unique peaks (>=2) match the same element
    2. OR a single very strong match (ratio > 10x) with high reference intensity

    RETURNS:
    --------
    dict with element identification results for each standard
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
            # Score each element by: number of matches * average ratio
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


def create_identification_summary_plot(all_standards_data, identification_results, unique_peaks_results):
    """
    Create a comprehensive summary plot showing identified elements for each standard.
    """
    standards = sorted(all_standards_data.keys())
    n_standards = len(standards)

    fig, axes = plt.subplots(n_standards, 1, figsize=(16, 4*n_standards))
    if n_standards == 1:
        axes = [axes]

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
            elem_base = identified.split()[0]  # Get base element (e.g., "Zn" from "Zn I")
            color = colors_elem.get(elem_base, colors_elem['default'])
        else:
            color = colors_elem['default']

        # Mark unique peaks
        for peak in unique_peaks[:15]:  # Top 15 peaks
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
    plt.savefig('plots/10_identification_summary.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved to plots/10_identification_summary.png")
    plt.close()


def run_regression_validation(standards_data, reference_lines, candidate_elements,
                               r_squared_threshold=0.7, tolerance_nm=0.35):
    """
    Run regression analysis on candidate elements across all standards.

    This is the FINAL validation gate - elements must show a linear relationship
    between intensity and concentration to be considered valid.

    PARAMETERS:
    -----------
    standards_data : dict
        Dictionary with standard names as keys, containing wavelengths and intensities
    reference_lines : list
        Reference spectral line database
    candidate_elements : list
        Elements to test
    r_squared_threshold : float
        Minimum R² required to pass (default: 0.7)

    RETURNS:
    --------
    dict with regression results for each element
    """
    print(f"\nRunning regression analysis on {len(candidate_elements)} candidate elements...")
    print(f"R² threshold for validation: {r_squared_threshold}")
    print("-" * 80)

    standard_names = sorted(standards_data.keys())

    # Assume alphabetical order = increasing concentration
    concentrations = {name: i + 1 for i, name in enumerate(standard_names)}
    conc_values = np.array([concentrations[name] for name in standard_names])

    element_results = {}
    validated_elements = []
    rejected_elements = []

    for element in candidate_elements:
        # Find strongest reference line for this element
        first_std = standards_data[standard_names[0]]
        wl_min, wl_max = first_std['wavelengths'].min(), first_std['wavelengths'].max()

        element_ref_lines = [
            ref for ref in reference_lines
            if ref['element'] == element
            and wl_min <= ref['wavelength_nm'] <= wl_max
        ]

        if not element_ref_lines:
            continue

        element_ref_lines.sort(key=lambda x: x['intensity'], reverse=True)
        strongest_line = element_ref_lines[0]
        target_wavelength = strongest_line['wavelength_nm']

        # Measure intensity at this wavelength in each standard
        intensities = []
        for std_name in standard_names:
            std_data = standards_data[std_name]
            wavelengths = std_data['wavelengths']
            spectrum = std_data['intensities']

            mask = np.abs(wavelengths - target_wavelength) <= tolerance_nm
            if np.any(mask):
                peak_intensity = np.max(spectrum[mask])
                intensities.append(peak_intensity)
            else:
                intensities.append(0)

        intensities = np.array(intensities)

        # Calculate R²
        if np.std(intensities) > 0:
            correlation = np.corrcoef(conc_values, intensities)[0, 1]
            r_squared = correlation ** 2
            slope, intercept = np.polyfit(conc_values, intensities, 1)
        else:
            r_squared = 0
            slope = 0
            intercept = np.mean(intensities)
            correlation = 0

        # Store results
        result = {
            'target_wavelength': target_wavelength,
            'concentrations': conc_values.tolist(),
            'intensities': intensities.tolist(),
            'intensities_by_standard': dict(zip(standard_names, intensities.tolist())),
            'r_squared': r_squared,
            'correlation': correlation,
            'slope': slope,
            'intercept': intercept,
            'passes_regression': r_squared >= r_squared_threshold
        }
        element_results[element] = result

        # Categorize
        if r_squared >= r_squared_threshold:
            validated_elements.append(element)
            status = "PASS"
        else:
            rejected_elements.append(element)
            status = "FAIL"

        print(f"  {element:<10} @ {target_wavelength:.2f}nm: R²={r_squared:.4f} [{status}]")
        print(f"             Intensities: {', '.join(f'{i:.1f}' for i in intensities)}")

    print("\n" + "-" * 80)
    print(f"REGRESSION SUMMARY:")
    print(f"  PASSED (R² >= {r_squared_threshold}): {validated_elements if validated_elements else 'None'}")
    print(f"  FAILED (R² < {r_squared_threshold}): {rejected_elements if rejected_elements else 'None'}")

    return {
        'element_results': element_results,
        'validated_elements': validated_elements,
        'rejected_elements': rejected_elements,
        'r_squared_threshold': r_squared_threshold,
        'concentrations': concentrations
    }


def create_regression_plot(regression_results, standards_data):
    """
    Create a detailed regression analysis plot showing intensity vs concentration
    for all candidate elements.
    """
    element_results = regression_results['element_results']
    validated = regression_results['validated_elements']
    rejected = regression_results['rejected_elements']

    # Get all elements sorted by R²
    all_elements = sorted(element_results.keys(),
                         key=lambda x: element_results[x]['r_squared'],
                         reverse=True)

    # Plot top 6 elements (3 best, 3 worst or all if fewer)
    n_plots = min(6, len(all_elements))

    if n_plots == 0:
        print("No elements to plot for regression analysis")
        return

    # Create figure
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))
    axes = axes.flatten()

    # Plot best elements first, then worst
    elements_to_plot = all_elements[:3] + all_elements[-3:] if len(all_elements) >= 6 else all_elements

    standard_names = sorted(standards_data.keys())
    colors = {'StandardA': '#1f77b4', 'StandardB': '#ff7f0e',
              'StandardC': '#2ca02c', 'StandardD': '#d62728'}

    for idx, elem in enumerate(elements_to_plot[:n_plots]):
        ax = axes[idx]
        result = element_results[elem]

        conc = np.array(result['concentrations'])
        intensities = np.array(result['intensities'])
        r_squared = result['r_squared']
        slope = result['slope']
        intercept = result['intercept']
        passes = result['passes_regression']

        # Plot data points with standard-specific colors
        for i, std_name in enumerate(standard_names):
            ax.scatter(conc[i], intensities[i], color=colors[std_name],
                      s=100, zorder=5, label=std_name, edgecolors='black', linewidths=1)

        # Plot regression line
        x_line = np.linspace(conc.min() - 0.5, conc.max() + 0.5, 100)
        y_line = slope * x_line + intercept

        line_color = 'green' if passes else 'red'
        line_style = '-' if passes else '--'
        ax.plot(x_line, y_line, color=line_color, linestyle=line_style,
               linewidth=2, alpha=0.7)

        # Add R² annotation
        status_text = "PASS ✓" if passes else "FAIL ✗"
        status_color = 'green' if passes else 'red'
        ax.text(0.05, 0.95, f"R² = {r_squared:.4f}\n{status_text}",
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               fontweight='bold', color=status_color,
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Labels
        ax.set_xlabel('Concentration (arbitrary units)', fontsize=10)
        ax.set_ylabel('Peak Intensity', fontsize=10)
        ax.set_title(f'{elem} @ {result["target_wavelength"]:.2f} nm',
                    fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Only show legend on first plot
        if idx == 0:
            ax.legend(loc='lower right', fontsize=8)

    # Hide unused subplots
    for idx in range(len(elements_to_plot), len(axes)):
        axes[idx].set_visible(False)

    # Add overall title
    fig.suptitle('Regression Analysis: Intensity vs Concentration\n'
                f'(R² ≥ {regression_results["r_squared_threshold"]} required for validation)',
                fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('plots/09_regression_validation.png', dpi=150, bbox_inches='tight')
    print("Plot saved to plots/09_regression_validation.png")
    plt.close()


def save_standard_plot(std_name, result, regression_results):
    """
    Save the identification plot for a single standard, showing only
    regression-validated elements.
    """
    wavelengths = result['wavelengths']
    baseline_corrected = result['baseline_corrected']
    validated = result['validated_elements']  # Already filtered by regression
    elem_results = result.get('improved_results', {}).get('element_results', {})
    peaks_data = result.get('improved_results', {}).get('peaks', {})
    peak_wavelengths = peaks_data.get('wavelengths', np.array([]))

    fig, ax = plt.subplots(figsize=(14, 8))

    ax.plot(wavelengths, baseline_corrected, color='#1f77b4', linewidth=0.5, alpha=0.7,
            label='Baseline-corrected spectrum')
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)

    # Color scheme for elements
    colors = ['#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2']

    labeled_positions = []

    for i, elem in enumerate(validated[:6]):
        color = colors[i % len(colors)]
        elem_data = elem_results.get(elem, {})
        hierarchy = elem_data.get('hierarchy', {})
        detected_lines = hierarchy.get('detected_lines', [])

        for line in detected_lines:
            ref_wl = line['wavelength_nm']
            for pw in peak_wavelengths:
                if abs(pw - ref_wl) < 0.3:
                    ax.axvline(x=pw, color=color, alpha=0.6, linewidth=2)

                    idx = np.argmin(np.abs(wavelengths - pw))
                    intensity = baseline_corrected[idx]

                    y_offset = 15
                    for lp in labeled_positions:
                        if abs(lp[0] - pw) < 15:
                            y_offset += 20

                    ax.annotate(
                        elem,
                        xy=(pw, intensity),
                        xytext=(0, y_offset), textcoords='offset points',
                        fontsize=9, color=color, fontweight='bold',
                        ha='center', rotation=45
                    )
                    labeled_positions.append((pw, intensity))
                    break

    # Create legend with R² values
    legend_elements = []
    for i, elem in enumerate(validated[:6]):
        r2 = regression_results['element_results'].get(elem, {}).get('r_squared', 0)
        z_score = elem_results.get(elem, {}).get('probability', {}).get('z_score', 0)
        legend_elements.append(
            plt.Line2D([0], [0], color=colors[i % len(colors)], linewidth=3,
                      label=f"{elem} (R²={r2:.3f}, z={z_score:.1f})")
        )

    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right',
                 title='Regression-Validated Elements', fontsize=9)

    # Add summary text
    n_peaks = len(peak_wavelengths)
    n_validated = len(validated)

    summary_text = f"Peaks detected: {n_peaks}\nRegression-validated: {n_validated}"
    if validated:
        summary_text += f"\nConfirmed: {', '.join(validated[:3])}"
    else:
        summary_text += "\n⚠ No elements passed regression"

    ax.text(0.02, 0.98, summary_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel('Wavelength (nm)', fontsize=12)
    ax.set_ylabel('Intensity (Baseline Corrected)', fontsize=12)
    ax.set_title(f'{std_name} - Element Identification\n'
                f'(Final validation: Regression R² ≥ 0.7 required)',
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_filename = f'plots/standard_{std_name[-1].lower()}_identification.png'
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_filename}")
    plt.close()


def main():
    data_dir = Path('data/standards')
    reference_dir = Path('data/reference')

    # Load reference spectral lines (once, shared across all standards)
    print("=" * 80)
    print("LOADING REFERENCE DATABASE")
    print("=" * 80)
    reference_lines = load_reference_spectral_lines(reference_dir)

    # ========== ANALYZE ALL STANDARDS ==========
    print("\n" + "=" * 80)
    print("ANALYZING ALL STANDARDS (A, B, C, D)")
    print("=" * 80)

    standard_names = ['StandardA', 'StandardB', 'StandardC', 'StandardD']
    all_results = {}

    for std_name in standard_names:
        result = analyze_single_standard(std_name, data_dir, reference_lines, save_plot=False)
        if result:
            all_results[std_name] = result

    # ========== NEW APPROACH: UNIQUE PEAK ANALYSIS ==========
    # This approach finds peaks that are UNIQUE to each standard
    # (much stronger in one standard vs others)
    # This is better than regression because each standard has a DIFFERENT element

    # Prepare standards data for unique peak analysis
    standards_data_for_analysis = {}
    for std_name, result in all_results.items():
        standards_data_for_analysis[std_name] = {
            'wavelengths': result['wavelengths'],
            'intensities': result['baseline_corrected']
        }

    # Find unique peaks per standard
    unique_peaks_results = find_unique_peaks_per_standard(
        standards_data_for_analysis,
        prominence_threshold=10,
        ratio_threshold=2.0,
        min_intensity=20
    )

    # Match unique peaks to elements
    identification_results = match_unique_peaks_to_elements(
        unique_peaks_results,
        reference_lines,
        tolerance_nm=0.35
    )

    # Create summary plot
    create_identification_summary_plot(
        standards_data_for_analysis,
        identification_results,
        unique_peaks_results
    )

    # ========== PRINT FINAL SUMMARY ==========
    print("\n" + "=" * 80)
    print("FINAL SUMMARY - ELEMENT IDENTIFICATION")
    print("=" * 80)
    print("\n*** Using UNIQUE PEAK ANALYSIS ***")
    print("    (Each standard has a DIFFERENT doped element)")
    print("    (Peaks must be ≥2x stronger than in other standards)")

    for std_name in standard_names:
        id_result = identification_results.get(std_name, {})
        identified = id_result.get('identified_element', None)
        confidence = id_result.get('confidence', 'UNKNOWN')

        print(f"\n{std_name}:")

        if identified:
            elem_data = id_result.get('element_matches', {}).get(identified, {})
            n_peaks = elem_data.get('n_matches', 0)
            max_ratio = elem_data.get('max_ratio', 0)
            print(f"  ✓ IDENTIFIED: {identified}")
            print(f"    Confidence: {confidence}")
            print(f"    Evidence: {n_peaks} unique peaks, up to {max_ratio:.1f}x stronger")

            # Show other candidates
            all_matches = id_result.get('all_matches_sorted', [])
            if len(all_matches) > 1:
                print(f"    Other candidates:")
                for elem, edata in all_matches[1:4]:
                    print(f"      - {elem}: {edata['n_matches']} peaks, {edata['avg_ratio']:.1f}x avg ratio")
        elif confidence == 'NO_SIGNAL':
            print(f"  ⚠ NO SIGNAL DETECTED")
            print(f"    This appears to be a blank/control sample")
            print(f"    (Sample intensity ≈ background intensity)")
        else:
            print(f"  ⚠ UNIDENTIFIED")
            print(f"    Reason: {confidence}")

    # Summary table
    print("\n" + "=" * 80)
    print("IDENTIFICATION SUMMARY TABLE")
    print("=" * 80)
    print(f"\n{'Standard':<12} {'Identified':<12} {'Confidence':<12} {'Evidence'}")
    print("-" * 60)
    for std_name in standard_names:
        id_result = identification_results.get(std_name, {})
        identified = id_result.get('identified_element', 'None')
        confidence = id_result.get('confidence', '-')
        if identified and identified != 'None':
            elem_data = id_result.get('element_matches', {}).get(identified, {})
            evidence = f"{elem_data.get('n_matches', 0)} peaks, {elem_data.get('max_ratio', 0):.1f}x"
        else:
            evidence = '-'
        print(f"{std_name:<12} {str(identified):<12} {confidence:<12} {evidence}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
