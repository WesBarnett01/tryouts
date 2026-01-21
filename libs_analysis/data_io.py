"""
Data I/O Module

Functions for loading and parsing LIBS spectral data and reference databases.
"""

import numpy as np
import csv
from pathlib import Path


def parse_spectral_file(filepath):
    """
    Parse a spectrometer data file and return wavelengths and intensities.

    The file format expected:
    - Header lines until ">>>>>Begin Spectral Data<<<<<"
    - Tab-separated wavelength and intensity values

    PARAMETERS:
    -----------
    filepath : str or Path
        Path to the spectral data file

    RETURNS:
    --------
    wavelengths : array
        Wavelength values in nm
    intensities : array
        Intensity values
    """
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
    """
    Load all spectral files from a standard directory and compute mean.

    Expects directory structure:
    standard_dir/
        BG/           <- Background files
            BG_*.txt
        SampleName/   <- Sample files (any name except BG)
            Sample_*.txt

    PARAMETERS:
    -----------
    standard_dir : Path
        Path to the standard directory

    RETURNS:
    --------
    wavelengths : array
        Common wavelength array
    mean_sample : array
        Mean sample intensity across all files
    mean_bg : array
        Mean background intensity across all files
    """
    standard_dir = Path(standard_dir)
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


def load_reference_spectral_lines(reference_dir):
    """
    Load all known spectral lines from reference CSV files.

    The reference files contain data about where specific elements emit light.
    Each element has characteristic wavelengths - like a fingerprint!

    PARAMETERS:
    -----------
    reference_dir : str or Path
        Directory containing reference CSV files

    RETURNS:
    --------
    reference_lines : list of dict
        Each dict contains:
        - wavelength_nm: Wavelength in nanometers
        - wavelength_angstrom: Original wavelength in Angstroms
        - element: Element name (e.g., "He I", "Na II")
        - intensity: Reference intensity value
    """
    reference_lines = []
    reference_path = Path(reference_dir)

    for csv_file in sorted(reference_path.glob('*.csv')):
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    wavelength_angstrom = float(row['Wavelength (Å)'])
                    wavelength_nm = wavelength_angstrom / 10.0

                    # Parse intensity (remove letters like 'P', 'c', etc.)
                    intensity_str = row['Intensity'].split()[0].replace(',', '')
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
                    continue

    print(f"Loaded {len(reference_lines)} reference spectral lines")
    return reference_lines
