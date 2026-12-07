"""Rebuild three report figures from saved evidence tables, without simulation.

Outputs go to results/report_figure_rebuild by default, preserving published figures.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/report_figure_rebuild')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = ROOT/'results/report_final_evidence/tables'
    prediction = pd.read_csv(base/'prediction_common_trace.csv')
    learning = pd.read_csv(base/'learning_curve.csv')
    pairs = pd.read_csv(ROOT/'results/report_strengthening_corrected/tables/ablation_pairs.csv')
    fig, ax = plt.subplots(figsize=(9, 4))
    names = ['persistence', 'frozen_prior', 'online_rls']
    x = np.arange(len(prediction))
    for i, name in enumerate(names):
        ax.bar(x+(i-1)*.25, prediction[name+'_mae'], .25, label=name)
    ax.set_xticks(x, prediction['scenario'], rotation=12)
    ax.set_ylabel('Temperature MAE (K)'); ax.legend(); fig.tight_layout()
    fig.savefig(args.output/'prediction_errors.png', dpi=160); plt.close(fig)
    scenarios = list(learning['scenario'].unique())
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(9, 3*len(scenarios)), squeeze=False)
    for ax, scenario in zip(axes[:, 0], scenarios):
        rows = learning[learning['scenario']==scenario].sort_values('block')
        for name in names:
            ax.plot(rows['block'], rows[name+'_mae'], marker='.', label=name)
        ax.set_title(scenario); ax.set_xlabel('Block'); ax.set_ylabel('MAE (K)'); ax.legend()
    fig.tight_layout(); fig.savefig(args.output/'learning_blocks.png', dpi=160); plt.close(fig)
    if pairs.duplicated(['variant','scenario']).any():
        raise ValueError('Duplicate ablation pairs; refusing to average silently')
    table = pairs.pivot(index='variant', columns='scenario', values='relative_percent_candidate_vs_off')
    values = table.to_numpy(dtype=float)
    limit = max(float(np.nanmax(np.abs(values))), 1e-8)
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(values, cmap='RdYlGn_r', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=15, ha='right')
    ax.set_yticks(range(len(table.index)), table.index)
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value): ax.text(j, i, f'{value:+.3f}%', ha='center', va='center')
    fig.colorbar(image, ax=ax, label='100 * (default loss / off loss - 1); negative = default better')
    fig.tight_layout(); fig.savefig(args.output/'verified_ablation_heatmap.png', dpi=160); plt.close(fig)
    print(f'Rebuilt 3 figures from saved tables: {args.output}')

if __name__=='__main__':
    main()
