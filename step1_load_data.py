#!/usr/bin/env python3
"""
================================================================================
STEP 1: LOAD RAW SPECTRAL DATA
================================================================================

This script loads the raw spectral data files from each standard.

INPUT:
    - data/standards/StandardA/  (sample and background files)
    - data/standards/StandardB/
    - data/standards/StandardC/
    - data/reference/            (element reference database)

OUTPUT:
    - Prints summary of loaded data
    - Saves intermediate data to step1_output.npz for next step

WHAT THIS STEP DOES:
    1. Reads all .txt spectral files for each standard
    2. Averages multiple measurements per standard
    3. Loads the reference database of known element spectral lines
"""

import numpy as np
from pathlib import Path
import pickle


def parse_spectral_file(filepath):
    """
    Parse a single spectrometer data file.

    The file format:
    - Header lines until ">>>>>Begin Spectral Data<<<<<"
    - Then tab-separated: wavelength (nm) | intensity

    Returns: wavelengths array, intensities array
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
    Load all spectral files from a standard directory.

    Directory structure expected:
        standard_dir/
            BG/           <- Background measurements
                BG_001.txt
                BG_002.txt
                ...
            SampleName/   <- Sample measurements (any folder name except BG)
                Sample_001.txt
                Sample_002.txt
                ...

    Returns:
        wavelengths: array of wavelength values (nm)
        mean_sample: averaged sample intensities
        mean_bg: averaged background intensities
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
        print(f"    ERROR: No sample directory found in {standard_dir}")
        return None, None, None

    # Load sample data
    sample_files = sorted(sample_dir.glob('*.txt'))
    print(f"    Found {len(sample_files)} sample files in {sample_dir.name}/")

    all_sample_intensities = []
    wavelengths = None

    for f in sample_files:
        wl, intensity = parse_spectral_file(f)
        if wavelengths is None:
            wavelengths = wl
        all_sample_intensities.append(intensity)

    # Load background data
    bg_files = sorted(bg_dir.glob('*.txt'))
    print(f"    Found {len(bg_files)} background files in BG/")

    all_bg_intensities = []
    for f in bg_files:
        _, intensity = parse_spectral_file(f)
        all_bg_intensities.append(intensity)

    mean_sample = np.mean(all_sample_intensities, axis=0)
    mean_bg = np.mean(all_bg_intensities, axis=0)

    return wavelengths, mean_sample, mean_bg


def load_reference_database(reference_dir):
    """
    Load the reference database of known element spectral lines.

    This database tells us WHERE each element emits light.
    For example: Zinc emits strongly at 472.2 nm, 481.0 nm, etc.

    Returns: list of dicts, each containing:
        - wavelength_nm: wavelength in nanometers
        - element: element name (e.g., "Zn I", "Cu II")
        - intensity: how strong this line typically is
    """
    import csv

    reference_lines = []
    reference_path = Path(reference_dir)

    csv_files = sorted(reference_path.glob('*.csv'))
    print(f"  Loading reference data from {len(csv_files)} CSV files...")

    for csv_file in csv_files:
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    # Wavelength is in Angstroms, convert to nm (divide by 10)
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
                        'intensity': intensity
                    })
                except (ValueError, KeyError):
                    continue

    return reference_lines


def main():
    """
    Main function for Step 1: Load all raw data.
    """
    print("=" * 80)
    print("STEP 1: LOAD RAW SPECTRAL DATA")
    print("=" * 80)

    # Configuration
    data_dir = Path('data/standards')
    reference_dir = Path('data/reference')
    standards_to_load = ['StandardA', 'StandardB', 'StandardC']

    # -------------------------------------------------------------------------
    # 1A: Load reference database
    # -------------------------------------------------------------------------
    print("\n[1A] Loading reference element database...")
    reference_lines = load_reference_database(reference_dir)
    print(f"  Loaded {len(reference_lines)} reference spectral lines")

    # Show some example elements
    elements = set(r['element'] for r in reference_lines)
    print(f"  Contains {len(elements)} unique elements/ions")
    print(f"  Examples: {list(elements)[:10]}")

    # -------------------------------------------------------------------------
    # 1B: Load raw spectral data for each standard
    # -------------------------------------------------------------------------
    print("\n[1B] Loading raw spectral data for each standard...")

    raw_data = {}

    for std_name in standards_to_load:
        std_dir = data_dir / std_name
        print(f"\n  {std_name}:")

        if not std_dir.exists():
            print(f"    WARNING: Directory not found!")
            continue

        wavelengths, mean_sample, mean_bg = load_standard_data(std_dir)

        if wavelengths is None:
            continue

        raw_data[std_name] = {
            'wavelengths': wavelengths,
            'raw_sample': mean_sample,
            'raw_bg': mean_bg
        }

        print(f"    Wavelength range: {wavelengths[0]:.1f} - {wavelengths[-1]:.1f} nm")
        print(f"    Number of points: {len(wavelengths)}")
        print(f"    Sample intensity range: {mean_sample.min():.1f} - {mean_sample.max():.1f}")
        print(f"    Background intensity range: {mean_bg.min():.1f} - {mean_bg.max():.1f}")

    # -------------------------------------------------------------------------
    # Save output for next step
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Saving output for Step 2...")

    output = {
        'raw_data': raw_data,
        'reference_lines': reference_lines
    }

    with open('step1_output.pkl', 'wb') as f:
        pickle.dump(output, f)

    print("  Saved to: step1_output.pkl")

    print("\n" + "=" * 80)
    print("STEP 1 COMPLETE")
    print("=" * 80)
    print("\nNext: Run step2_preprocessing.py")


if __name__ == '__main__':
    main()
