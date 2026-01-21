"""
LIBS Element Identification Package

A comprehensive toolkit for identifying elements in LIBS (Laser-Induced
Breakdown Spectroscopy) data using multiple validation approaches.

Modules:
--------
- baseline: ALS baseline correction algorithms
- data_io: Data loading and parsing functions
- peak_detection: Peak finding with shape validation
- element_matching: Reference database matching
- validation: Statistical validation methods
- unique_peak_analysis: Differential analysis across standards
- plotting: Visualization functions
"""

from .baseline import als_baseline, apply_als_baseline_correction
from .data_io import load_reference_spectral_lines, load_standard_data, parse_spectral_file
from .peak_detection import find_peaks, find_peaks_with_shape_validation, calculate_fwhm
from .element_matching import (
    match_peaks_to_elements,
    create_constrained_reference,
    TARGET_ELEMENTS,
    MATRIX_ELEMENTS
)
from .unique_peak_analysis import (
    find_unique_peaks_per_standard,
    match_unique_peaks_to_elements
)
from .plotting import create_identification_summary_plot, create_regression_analysis_plot

__version__ = '1.0.0'
__all__ = [
    'als_baseline',
    'apply_als_baseline_correction',
    'load_reference_spectral_lines',
    'load_standard_data',
    'parse_spectral_file',
    'find_peaks',
    'find_peaks_with_shape_validation',
    'calculate_fwhm',
    'match_peaks_to_elements',
    'create_constrained_reference',
    'TARGET_ELEMENTS',
    'MATRIX_ELEMENTS',
    'find_unique_peaks_per_standard',
    'match_unique_peaks_to_elements',
    'create_identification_summary_plot',
    'create_regression_analysis_plot',
]
