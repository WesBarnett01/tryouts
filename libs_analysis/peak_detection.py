"""
Peak Detection Module

Functions for finding and validating peaks in LIBS spectra,
including FWHM-based shape validation.
"""

import numpy as np


def calculate_fwhm(wavelengths, intensities, peak_idx):
    """
    Calculate Full Width at Half Maximum (FWHM) for a peak.

    FWHM tells us how "wide" a peak is at half its height.
    Real emission lines should have consistent widths based on
    spectrometer resolution (typically 0.1-0.5 nm for LIBS).

    Peaks that are:
    - Too narrow (< 0.05 nm): Probably noise/cosmic rays
    - Too wide (> 2 nm): Probably unresolved multiplets or artifacts

    PARAMETERS:
    -----------
    wavelengths : array
        Wavelength values
    intensities : array
        Intensity values
    peak_idx : int
        Index of the peak in the arrays

    RETURNS:
    --------
    fwhm : float or None
        FWHM in nm, or None if can't be calculated
    """
    peak_intensity = intensities[peak_idx]
    half_max = peak_intensity / 2

    # Find left side of peak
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


def find_peaks(wavelengths, intensities, threshold_percentile=90, min_prominence=50):
    """
    Find peaks (spikes) in the spectrum data.

    PARAMETERS:
    -----------
    wavelengths : array
        Wavelength values
    intensities : array
        Intensity values
    threshold_percentile : float
        Percentile threshold for peak detection (default: 90)
    min_prominence : float
        Minimum prominence required (default: 50)

    RETURNS:
    --------
    peak_wavelengths : array
        Wavelengths of detected peaks
    peak_intensities : array
        Intensities of detected peaks
    """
    threshold = np.percentile(intensities, threshold_percentile)

    peak_wavelengths = []
    peak_intensities = []

    for i in range(1, len(intensities) - 1):
        # Local maximum check
        if intensities[i] > intensities[i-1] and intensities[i] > intensities[i+1]:
            if intensities[i] > threshold:
                # Check prominence
                window_start = max(0, i - 10)
                window_end = min(len(intensities), i + 10)
                local_min = np.min(intensities[window_start:window_end])
                prominence = intensities[i] - local_min

                if prominence > min_prominence:
                    peak_wavelengths.append(wavelengths[i])
                    peak_intensities.append(intensities[i])

    print(f"Found {len(peak_wavelengths)} significant peaks")
    return np.array(peak_wavelengths), np.array(peak_intensities)


def find_peaks_with_shape_validation(wavelengths, intensities, threshold_percentile=85,
                                      min_prominence=30, min_fwhm=0.05, max_fwhm=2.0):
    """
    Find peaks with shape validation (FWHM filtering).

    This is an enhanced version that validates peak shapes to filter
    out noise and artifacts.

    PARAMETERS:
    -----------
    wavelengths : array
        Wavelength values
    intensities : array
        Intensity values
    threshold_percentile : float
        Percentile threshold (default: 85)
    min_prominence : float
        Minimum prominence (default: 30)
    min_fwhm : float
        Minimum acceptable FWHM in nm (default: 0.05)
    max_fwhm : float
        Maximum acceptable FWHM in nm (default: 2.0)

    RETURNS:
    --------
    peak_wavelengths : array
    peak_intensities : array
    peak_fwhms : array
    """
    threshold = np.percentile(intensities, threshold_percentile)

    peak_wavelengths = []
    peak_intensities = []
    peak_fwhms = []
    rejected_peaks = {'too_narrow': 0, 'too_wide': 0, 'low_prominence': 0}

    for i in range(1, len(intensities) - 1):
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

                # Calculate FWHM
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
