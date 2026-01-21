#!/usr/bin/env python3
"""
Generate a visualization of the LIBS analysis pipeline.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def create_pipeline_diagram():
    fig, ax = plt.subplots(figsize=(16, 20))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 20)
    ax.set_aspect('equal')
    ax.axis('off')

    # Colors
    colors = {
        'step': '#4A90D9',
        'data': '#7CB342',
        'output': '#FF8F00',
        'improvement': '#AB47BC',
        'arrow': '#424242',
        'header': '#1565C0'
    }

    def draw_box(x, y, width, height, text, color, fontsize=10, bold=False):
        box = FancyBboxPatch(
            (x - width/2, y - height/2), width, height,
            boxstyle="round,pad=0.03,rounding_size=0.2",
            facecolor=color, edgecolor='#333333', linewidth=2, alpha=0.9
        )
        ax.add_patch(box)
        weight = 'bold' if bold else 'normal'
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                fontweight=weight, color='white', wrap=True)

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=colors['arrow'],
                                 lw=2, mutation_scale=15))

    def draw_side_box(x, y, width, height, text, color):
        box = FancyBboxPatch(
            (x - width/2, y - height/2), width, height,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=color, edgecolor='#333333', linewidth=1.5, alpha=0.85
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=8,
                color='white', wrap=True)

    # Title
    ax.text(8, 19.3, 'LIBS Heavy Metal Detection Pipeline', ha='center', va='center',
            fontsize=18, fontweight='bold', color='#1a1a1a')
    ax.text(8, 18.7, 'Laser-Induced Breakdown Spectroscopy Analysis', ha='center', va='center',
            fontsize=11, color='#555555')

    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    y1 = 17.2
    draw_box(8, y1, 6, 1.0, 'STEP 1: Load Data', colors['step'], fontsize=12, bold=True)

    # Inputs
    draw_side_box(2.5, y1, 3.5, 0.7, 'Raw Spectra\n(.csv files)', colors['data'])
    draw_side_box(13.5, y1, 3.5, 0.7, 'Reference DB\n(NIST lines)', colors['data'])
    draw_arrow(4.3, y1, 5, y1)
    draw_arrow(11.7, y1, 11, y1)

    # =========================================================================
    # STEP 2: Preprocessing
    # =========================================================================
    y2 = 15.0
    draw_arrow(8, y1 - 0.5, 8, y2 + 0.7)
    draw_box(8, y2, 6, 1.2, 'STEP 2: Preprocessing', colors['step'], fontsize=12, bold=True)

    # Preprocessing details
    draw_side_box(2.5, y2 + 0.3, 3.8, 0.5, 'Baseline correction', colors['output'])
    draw_side_box(2.5, y2 - 0.3, 3.8, 0.5, 'Noise estimation', colors['output'])
    draw_side_box(13.5, y2 + 0.3, 3.8, 0.5, 'Peak detection', colors['output'])
    draw_side_box(13.5, y2 - 0.3, 3.8, 0.5, 'SNR calculation', colors['output'])

    # =========================================================================
    # STEP 3: Find Unique Peaks
    # =========================================================================
    y3 = 12.5
    draw_arrow(8, y2 - 0.6, 8, y3 + 0.8)
    draw_box(8, y3, 6, 1.4, 'STEP 3: Find Unique Peaks', colors['step'], fontsize=12, bold=True)

    # Step 3 details
    draw_side_box(2.5, y3 + 0.35, 3.8, 0.55, 'Compare std vs blank', colors['output'])
    draw_side_box(2.5, y3 - 0.35, 3.8, 0.55, 'Ratio threshold > 3x', colors['output'])
    draw_side_box(13.5, y3, 3.8, 0.7, 'Unique peaks\nper standard', colors['data'])

    # =========================================================================
    # STEP 4: Match Elements (with improvements)
    # =========================================================================
    y4 = 9.0
    draw_arrow(8, y3 - 0.7, 8, y4 + 1.3)
    draw_box(8, y4, 6.5, 2.2, 'STEP 4: Match Elements\n\n(Improved Algorithm)', colors['step'], fontsize=12, bold=True)

    # Improvements - left side
    draw_side_box(2.3, y4 + 0.9, 4.0, 0.5, '① Strongest-line\n    verification', colors['improvement'])
    draw_side_box(2.3, y4 + 0.3, 4.0, 0.5, '② Ionization state\n    comparison (I vs II)', colors['improvement'])
    draw_side_box(2.3, y4 - 0.3, 4.0, 0.5, '③ Score-ratio\n    confidence', colors['improvement'])
    draw_side_box(2.3, y4 - 0.9, 4.0, 0.5, '④ Regression\n    analysis (R²)', colors['improvement'])

    # Outputs - right side
    draw_side_box(13.7, y4 + 0.5, 3.8, 0.7, 'Element ID\n+ confidence', colors['data'])
    draw_side_box(13.7, y4 - 0.5, 3.8, 0.7, 'Ambiguity\ndetection', colors['data'])

    # =========================================================================
    # STEP 5: Visualize Results
    # =========================================================================
    y5 = 5.8
    draw_arrow(8, y4 - 1.1, 8, y5 + 0.6)
    draw_box(8, y5, 6, 1.0, 'STEP 5: Visualize Results', colors['step'], fontsize=12, bold=True)

    draw_side_box(13.5, y5, 3.8, 0.7, 'Final plots\n(.png files)', colors['output'])

    # =========================================================================
    # Results Box
    # =========================================================================
    y6 = 3.5
    draw_arrow(8, y5 - 0.5, 8, y6 + 1.0)

    # Results box
    results_box = FancyBboxPatch(
        (3, y6 - 1.0), 10, 2.0,
        boxstyle="round,pad=0.03,rounding_size=0.3",
        facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=3
    )
    ax.add_patch(results_box)

    ax.text(8, y6 + 0.5, 'IDENTIFICATION RESULTS', ha='center', va='center',
            fontsize=11, fontweight='bold', color='#1B5E20')

    results_text = (
        'Standard A → Cr I (Chromium)    HIGH confidence\n'
        'Standard B → Pb I (Lead)           HIGH confidence\n'
        'Standard C → Zn I (Zinc)            HIGH confidence'
    )
    ax.text(8, y6 - 0.35, results_text, ha='center', va='center',
            fontsize=10, family='monospace', color='#1B5E20')

    # =========================================================================
    # Legend
    # =========================================================================
    legend_y = 1.0
    legend_items = [
        (2.5, 'Processing Step', colors['step']),
        (5.5, 'Input/Output Data', colors['data']),
        (8.5, 'File Output', colors['output']),
        (11.8, 'Algorithm Improvement', colors['improvement']),
    ]

    for x, label, color in legend_items:
        box = FancyBboxPatch(
            (x - 0.3, legend_y - 0.15), 0.6, 0.3,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor=color, edgecolor='#333333', linewidth=1
        )
        ax.add_patch(box)
        ax.text(x + 0.5, legend_y, label, ha='left', va='center', fontsize=9, color='#333333')

    plt.tight_layout()
    plt.savefig('plots/pipeline_diagram.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("Saved: plots/pipeline_diagram.png")
    plt.close()


if __name__ == '__main__':
    create_pipeline_diagram()
