"""
Baseline Correction Module

Implements Asymmetric Least Squares (ALS) baseline correction for
removing background drift from LIBS spectra.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def als_baseline(intensities, lam=1e6, p=0.01, max_iterations=10):
    """
    Asymmetric Least Squares (ALS) baseline correction.

    This is a smarter baseline correction method than polynomial fitting.
    It finds a smooth curve that follows the "bottom" of the spectrum.

    HOW IT WORKS:
    -------------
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
    p : float (default: 0.01)
        Asymmetry parameter - this is the key to ALS!
        - p = 0.01 means: positive deviations are penalized 99x more than negative
        - Smaller p = baseline sinks lower (more aggressive peak ignoring)
    max_iterations : int (default: 10)
        How many times to repeat the fitting process.

    RETURNS:
    --------
    baseline : array
        The estimated baseline curve (same length as input)
    """
    n = len(intensities)
    y = np.asarray(intensities)

    # Create the smoothness matrix (second derivative operator)
    diag = np.ones(n)
    D = sparse.diags([diag, -2*diag, diag], [0, 1, 2], shape=(n-2, n))

    # D.T @ D gives us a matrix that penalizes "wiggliness"
    H = lam * D.T @ D

    # Initialize weights
    w = np.ones(n)

    # Iteratively refine the baseline
    for iteration in range(max_iterations):
        W = sparse.diags(w, 0)
        z = spsolve((W + H).tocsc(), w * y)

        # Update weights based on residuals (ASYMMETRY)
        residuals = y - z
        w_new = p * (residuals > 0) + (1 - p) * (residuals <= 0)

        if np.allclose(w, w_new, rtol=1e-6):
            break

        w = w_new

    return z


def apply_als_baseline_correction(wavelengths, intensities, lam=1e6, p=0.01):
    """
    Apply ALS baseline correction to a spectrum.

    PARAMETERS:
    -----------
    wavelengths : array
        Wavelength values (not used in calculation, but kept for consistency)
    intensities : array
        Raw intensity values
    lam : float
        Smoothness parameter (default: 1e6)
    p : float
        Asymmetry parameter (default: 0.01)

    RETURNS:
    --------
    corrected : array
        Baseline-corrected spectrum
    baseline : array
        The estimated baseline curve
    """
    baseline = als_baseline(intensities, lam=lam, p=p)
    corrected = intensities - baseline

    return corrected, baseline
