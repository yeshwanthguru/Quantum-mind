"""Figures of the manuscript, drawn from the stored benchmark results: python paper/figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE.parent / 'benchmarks' / 'results'
INK, MUTED, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
JS = (1, 2, 3, 4, 6, 12)
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.edgecolor': BASE, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'legend.frameon': False, 'lines.solid_capstyle': 'round'})


def load(study, name):
    return json.loads((RESULTS / study / (name + '.json')).read_text())


def save(fig, name):
    (HERE / 'figures').mkdir(exist_ok=True)
    fig.savefig(HERE / 'figures' / (name + '.png'), dpi=200, bbox_inches='tight', facecolor='white', metadata={'Software': None})
    plt.close(fig)


def survival():
    R, people = load('zeno_reanalysis', 'original'), {'1': (75, 71, 73, 70, 71, 64), '2': (90, 89, 88, 95, 81, 73)}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    x = np.arange(len(JS))
    for ax, e in zip(axes, '12'):
        d = R[e]['schedules']
        y, n = np.array(d['observed']), np.array(people[e])
        z = 1.96                                                      # Wilson interval
        mid, half = (y + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(y * (1 - y) / n + z * z / 4 / n**2) / (1 + z * z / n)
        for key, label, c in (('eq. 3 (published)', 'Published formula (eq. 3)', BLUE),
                              ('square-root POVM, exact (eq. S5)', 'Stated quantum model, exact', ORANGE),
                              ('eq. 4 (Bayesian)', 'Their Bayesian rival', AQUA)):
            ax.plot(x, d['predicted'][key], color=c, lw=2, label=label)
        ax.errorbar(x, y, yerr=[y - (mid - half), mid + half - y], fmt='o', ms=6, color=INK, ecolor=MUTED, elinewidth=1, mec='white', mew=1,
                    label='Data, 95% interval', zorder=5)
        ax.set(title='Experiment %s' % e, xticks=x, xticklabels=JS,
               xlabel='Judgements while reading 12 pieces of evidence', ylim=(0.2, 0.9))
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Share who never said "guilty"')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=8, columnspacing=1.2, handlelength=1.6)
    fig.tight_layout()
    save(fig, 'survival')


def regret():
    T = load('wrong_human_model', 'matrix')['truth']
    rows = [('qubit', 'Qubit'), ('reset chain', 'Reset chain'), ('Markov', 'Markov switching'), ('equal average', 'Average of four models'),
            ('model-free rule', 'Rule learnt without a model'), ('never ask', 'Never ask')]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, sharex=True)
    for ax, h in zip(axes, ('qubit', 'reset chain')):
        for i, (p, _) in enumerate(rows):
            r = T[h]['planners'][p]
            ax.plot(r['interval'], [i, i], color=BLUE, lw=2, alpha=0.45)
            ax.plot(r['mean'], i, 'o', color=BLUE, ms=7, mec='white', mew=1)
        ax.axvline(0.02, color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.text(0.022, 0.0, 'practical loss: 0.02', color=MUTED, fontsize=8, va='center')
        ax.set(title='People follow the %s' % h, yticks=range(len(rows)), yticklabels=[n for _, n in rows], xlabel='Expected cost lost',
               xticks=[0, 0.04, 0.08, 0.12], xlim=(-0.003, 0.145))
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', length=0)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, 'regret')


def budget():
    S = load('qaoa_evaluation_choices', 'results')['summary']
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    names = {'allocation': 'Task allocation', 'grasps': 'Grasp selection', 'slots': 'Slot scheduling', 'sensor': 'Sensor scheduling'}
    for ax, (f, title) in zip(axes, names.items()):
        for key, label, c in (('QAOA-XY fixed p=2', 'QAOA, keeps constraints', BLUE),
                              ('QAOA-X fixed p=2', 'QAOA with penalty', ORANGE),
                              ('SA-moves tuned', 'Annealing on valid plans', AQUA), ('random feasible', 'Random valid plans', '#8a8a8a')):
            b = [k for k in ('16', '64', '256', '1024', '4096') if k in S[f][key]]
            ax.plot([int(k) for k in b], [S[f][key][k][0] for k in b], color=c, lw=2, label=label)
        ax.set_xscale('log', base=2)
        ax.set(title=title, xticks=[16, 256, 4096], xticklabels=['16', '256', '4,096'], ylim=(-0.02, 1.04))
        ax.minorticks_off()
    axes[0].set_ylabel('Chance of the best plan')
    fig.supxlabel('Candidate plans evaluated (simulated)', fontsize=9, color=MUTED)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.09), fontsize=8, columnspacing=1.2, handlelength=1.6)
    fig.tight_layout()
    save(fig, 'budget')


if __name__ == '__main__':
    survival()
    regret()
    budget()
