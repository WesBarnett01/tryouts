#!/usr/bin/env python3
"""
================================================================================
LIBS ELEMENT IDENTIFICATION PIPELINE
================================================================================

Master script that runs all analysis steps in sequence.

USAGE:
    python run_pipeline.py           # Run all steps
    python run_pipeline.py --from 3  # Start from step 3 (uses cached data)

THE PIPELINE AT A GLANCE:
================================================================================

    +------------------+
    |  RAW DATA FILES  |
    |  data/standards/ |
    |  data/reference/ |
    +--------+---------+
             |
             v
    +------------------+     Output: step1_output.pkl
    |  STEP 1: LOAD    |
    |  Load spectral   |     WHAT: Parse files, average measurements
    |  data & reference|     DEBUG: Check file format, missing data
    +--------+---------+
             |
             v
    +------------------+     Output: step2_output.pkl
    |  STEP 2: PREPROC |             plots/step2_preprocessing.png
    |  Background sub  |
    |  Baseline correct|     WHAT: Remove noise & baseline drift
    +--------+---------+     DEBUG: Check baseline fit, negative values
             |
             v
    +------------------+     Output: step3_output.pkl
    |  STEP 3: PEAKS   |             plots/step3_unique_peaks.png
    |  Find UNIQUE     |
    |  peaks per std   |     WHAT: Find peaks stronger in one std vs others
    +--------+---------+     DEBUG: Tune RATIO_THRESHOLD, MIN_INTENSITY
             |
             v
    +------------------+     Output: step4_output.pkl
    |  STEP 4: MATCH   |             plots/step4_element_matching.png
    |  Match peaks to  |
    |  element database|     WHAT: Look up peak wavelengths in reference
    +--------+---------+     DEBUG: Tune TOLERANCE_NM
             |
             v
    +------------------+     Output: plots/step5_final_summary.png
    |  STEP 5: VISUAL  |             plots/step5_validation.png
    |  Final plots &   |
    |  validation      |     WHAT: Verify results make sense
    +------------------+     DEBUG: Check bar charts for uniqueness

================================================================================
TROUBLESHOOTING GUIDE:
================================================================================

PROBLEM: No unique peaks found
  -> Try lowering RATIO_THRESHOLD in step3 (default: 2.0)
  -> Try lowering MIN_INTENSITY in step3 (default: 20)
  -> Check step2 plot - is baseline correction removing real peaks?

PROBLEM: Wrong element identified
  -> Check step5 validation plot - is the bar really unique?
  -> Try adjusting TOLERANCE_NM in step4 (default: 0.35 nm)
  -> Verify reference database contains the expected element

PROBLEM: Peaks match multiple elements
  -> This is normal - many elements have overlapping lines
  -> The algorithm picks based on: more matches + higher ratio
  -> Consider which elements make physical sense

PROBLEM: No signal in a standard
  -> This may be a blank/control sample
  -> Or there may be a data collection issue
  -> Check the raw data files

================================================================================
"""

import subprocess
import sys
from pathlib import Path


def print_pipeline_diagram():
    """Print the pipeline flow diagram."""
    diagram = """
================================================================================
                    LIBS ELEMENT IDENTIFICATION PIPELINE
================================================================================

                              +------------------+
                              |    RAW DATA      |
                              |  data/standards/ |
                              |  data/reference/ |
                              +--------+---------+
                                       |
                                       v
                    +------------------------------------------+
                    |         STEP 1: LOAD DATA                |
                    |  - Parse spectral data files             |
                    |  - Average multiple measurements         |
                    |  - Load element reference database       |
                    +------------------------------------------+
                                       |
                                       v
                    +------------------------------------------+
                    |         STEP 2: PREPROCESSING            |
                    |  - Subtract background (blank) signal    |
                    |  - ALS baseline correction               |
                    |  -> Removes noise and baseline drift     |
                    +------------------------------------------+
                                       |
                                       v
                    +------------------------------------------+
                    |         STEP 3: FIND UNIQUE PEAKS        |
                    |  - Detect peaks above threshold          |
                    |  - Compare each peak across standards    |
                    |  - Keep peaks that are MUCH stronger     |
                    |    in one standard vs others             |
                    +------------------------------------------+
                                       |
                                       v
                    +------------------------------------------+
                    |         STEP 4: MATCH TO ELEMENTS        |
                    |  - Look up peak wavelengths in database  |
                    |  - Score elements by # of matches        |
                    |  - Identify dominant element per std     |
                    +------------------------------------------+
                                       |
                                       v
                    +------------------------------------------+
                    |         STEP 5: VISUALIZE & VALIDATE     |
                    |  - Generate summary plots                |
                    |  - Create validation bar charts          |
                    |  - Print final identification table      |
                    +------------------------------------------+
                                       |
                                       v
                              +------------------+
                              |     RESULTS      |
                              |  Element IDs +   |
                              |  Confidence      |
                              +------------------+

================================================================================
"""
    print(diagram)


def run_step(step_num, script_name, description):
    """Run a single pipeline step."""
    print("\n" + "=" * 80)
    print(f"RUNNING STEP {step_num}: {description}")
    print("=" * 80)

    script_path = Path(script_name)
    if not script_path.exists():
        print(f"ERROR: Script not found: {script_name}")
        return False

    result = subprocess.run([sys.executable, script_name],
                          capture_output=False)

    if result.returncode != 0:
        print(f"\nERROR: Step {step_num} failed!")
        return False

    return True


def main():
    """Run the complete pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description='LIBS Element Identification Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run_pipeline.py           # Run all steps
    python run_pipeline.py --from 3  # Start from step 3 (requires step2_output.pkl)
    python run_pipeline.py --diagram # Just show the pipeline diagram
        """
    )
    parser.add_argument('--from', dest='start_step', type=int, default=1,
                       help='Start from this step (1-5)')
    parser.add_argument('--diagram', action='store_true',
                       help='Just show the pipeline diagram and exit')

    args = parser.parse_args()

    # Just show diagram if requested
    if args.diagram:
        print_pipeline_diagram()
        return

    # Print header
    print_pipeline_diagram()

    print("\n" + "#" * 80)
    print("#" + " " * 78 + "#")
    print("#" + "       STARTING PIPELINE EXECUTION".center(78) + "#")
    print("#" + " " * 78 + "#")
    print("#" * 80)

    # Define steps
    steps = [
        (1, 'step1_load_data.py', 'LOAD DATA'),
        (2, 'step2_preprocessing.py', 'PREPROCESSING'),
        (3, 'step3_find_unique_peaks.py', 'FIND UNIQUE PEAKS'),
        (4, 'step4_match_elements.py', 'MATCH TO ELEMENTS'),
        (5, 'step5_visualize.py', 'VISUALIZE & VALIDATE'),
    ]

    # Check if starting from later step
    if args.start_step > 1:
        required_file = f'step{args.start_step - 1}_output.pkl'
        if not Path(required_file).exists():
            print(f"\nERROR: Cannot start from step {args.start_step}")
            print(f"       Required input file not found: {required_file}")
            print(f"       Run previous steps first, or start from step 1")
            return

        print(f"\nStarting from step {args.start_step}")
        print(f"Using cached data from: {required_file}")

    # Run steps
    for step_num, script, description in steps:
        if step_num < args.start_step:
            print(f"\n[Skipping Step {step_num}: {description}]")
            continue

        success = run_step(step_num, script, description)
        if not success:
            print(f"\nPipeline stopped at step {step_num}")
            print("Fix the error and re-run with: python run_pipeline.py --from {step_num}")
            return

    # Final summary
    print("\n" + "#" * 80)
    print("#" + " " * 78 + "#")
    print("#" + "       PIPELINE COMPLETE!".center(78) + "#")
    print("#" + " " * 78 + "#")
    print("#" * 80)

    print("""
OUTPUT FILES:
-------------
Data files (for debugging):
    step1_output.pkl  - Raw loaded data
    step2_output.pkl  - Preprocessed spectra
    step3_output.pkl  - Unique peaks per standard
    step4_output.pkl  - Element identification results

Plots (for visual inspection):
    plots/step2_preprocessing.png  - Background & baseline correction
    plots/step3_unique_peaks.png   - Unique peaks per standard
    plots/step4_element_matching.png - Element matches
    plots/step5_final_summary.png  - Final identification summary
    plots/step5_validation.png     - Validation bar charts

TO DEBUG:
---------
1. Look at step2_preprocessing.png - is baseline correction reasonable?
2. Look at step3_unique_peaks.png - are unique peaks being found?
3. Look at step4_element_matching.png - are elements matching correctly?
4. Look at step5_validation.png - is the identified peak truly unique?
    """)


if __name__ == '__main__':
    main()
