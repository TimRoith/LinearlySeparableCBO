"""
Scan the per-run JSON cache for a benchmark config and print a table of the
median optimality gap f(x_best) - f_min over seeds: rows = methods, columns =
problems. The console view also lists success rates w.r.t. the config's
success_thresh, for reference. Also writes a .tex file with a booktabs table
of the median gaps (best method per problem in bold) for inclusion in a paper.

Usage:
    python aggregate_table.py <config.yaml>
"""
import sys, json
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).parent.parent))
from config_utils import load_config

METHOD_LABELS = {
    'cbo_standard': r'CBO on $g$',
    'cbo_transformed': r'CBO on $f=g \circ W$',
    'rotfun': r'CBO on $\tilde{g} = f \circ \tilde{W}^\dagger$',
    'rotnoise': r'CBO with transformed noise',
    'splitdim': r'Componentwise CBO on $\tilde{g}$',
    'cmaes': r'BIPOP-CMA-ES on $f=g \circ W$',
    'lbfgsb': r'Multi-start L-BFGS-B on $f=g \circ W$',
}

PROBLEM_LABELS = {
    'rastrigin': 'Rastrigin',
    'rastrigin_like': 'Rastrigin-Like',
    'sphere': 'Squared Norm',
    'different_powers': 'Different Powers',
    'different_powers_offset0': 'Different Powers ($S=0$)',
    'different_powers_offset10': 'Different Powers ($S=10$)',
    'microring': 'Microring Array',
}


def problem_label(problem_cfg):
    """Must match run_benchmark.py's problem_label -- the identifier used for
    result caching/aggregation, defaulting to `name` unless `label` is set to
    disambiguate multiple entries sharing the same `name`."""
    return problem_cfg.get('label', problem_cfg['name'])


def tex_escape(s):
    return s.replace('_', r'\_')


def round_gap(g):
    """Gap at displayed precision (2 significant digits); gaps <= 0, which only
    arise from float round-off at the optimum, count as 0."""
    return float(f'{max(g, 0.0):.1e}')


def fmt_gap(g, tex=True, bold=False):
    """e.g. 3.1e-04 -> $3.1 \\cdot 10^{-4}$ (tex) or '3.1e-04' (console)."""
    g = round_gap(g)
    if not tex:
        return f'{g:.1e}'
    if g == 0:
        body = '0'
    else:
        mant, exp = f'{g:.1e}'.split('e')
        exp = int(exp)
        body = mant if exp == 0 else rf'{mant} \cdot 10^{{{exp}}}'
    return rf'$\boldsymbol{{{body}}}$' if bold else f'${body}$'


def build_latex_table(methods, problems, gaps, q_recoveries):
    medians = {m: {p: np.median(gaps[m][p]) if gaps[m][p] else None for p in problems}
               for m in methods}
    # best per column at displayed precision, so displayed ties are all bold
    best = {}
    for p in problems:
        vals = [round_gap(medians[m][p]) for m in methods if medians[m][p] is not None]
        best[p] = min(vals) if vals else None

    col_spec = 'l' + 'c' * len(problems)
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\begin{tabular}{' + col_spec + '}',
        r'\toprule',
        'Method & ' + ' & '.join(PROBLEM_LABELS.get(p, tex_escape(p)) for p in problems) + r' \\',
        r'\midrule',
    ]
    for m in methods:
        cells = []
        for p in problems:
            med = medians[m][p]
            if med is None:
                cells.append('n/a')
                continue
            cell = fmt_gap(med, bold=round_gap(med) == best[p])
            q_runs = q_recoveries[m][p]
            if q_runs:
                fracs = [q['true'] / (q['true'] + q['missed']) for q in q_runs]
                cell += f' ({100 * np.mean(fracs):.0f}\\%)'
            cells.append(cell)
        lines.append(tex_escape(METHOD_LABELS.get(m, m)) + ' & ' + ' & '.join(cells) + r' \\')
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\caption{Median optimality gap $f(x_{\mathrm{best}}) - f_{\min}$ over seeds '
        r'(best per problem in bold). In parentheses: mean fraction of recovered '
        r'directions for methods that estimate $W$.}',
        r'\label{tab:median-gaps}',
        r'\end{table}',
    ]
    return '\n'.join(lines) + '\n'


def main():
    config_name = sys.argv[1] if len(sys.argv) > 1 else 'benchmark_d100.yaml'
    cfg = load_config(config_name)
    config_stem = Path(config_name).stem
    results_dir = Path(__file__).parent.parent / 'results'
    runs_dir = results_dir / f'{config_stem}_runs'

    methods = cfg['methods']
    problems = [problem_label(p) for p in cfg['problems']]
    n_seeds = cfg['n_seeds']

    gaps = {m: {p: [] for p in problems} for m in methods}
    successes = {m: {p: [] for p in problems} for m in methods}
    q_recoveries = {m: {p: [] for p in problems} for m in methods}
    missing = []
    for m in methods:
        for p in problems:
            for s in range(n_seeds):
                path = runs_dir / f'{m}_{p}_s{s}.json'
                if not path.exists():
                    missing.append(path.name)
                    continue
                with open(path) as fh:
                    res = json.load(fh)
                # run files from before 'gap' was stored only carry f_best/f_min
                gaps[m][p].append(res['gap'] if 'gap' in res else res['f_best'] - res['f_min'])
                successes[m][p].append(res['success'])
                q_recovery = res.get('q_recovery')
                if q_recovery is not None:
                    q_recoveries[m][p].append(q_recovery)

    label_width = max(len(METHOD_LABELS.get(m, m)) for m in methods) + 2
    col_width = max(24, max(len(p) for p in problems) + 2)

    print('Median gap  [success rate, completed/total seeds]')
    header = ' ' * label_width + ''.join(f'{p:>{col_width}}' for p in problems)
    print(header)
    print('-' * len(header))
    for m in methods:
        row = f'{METHOD_LABELS.get(m, m):<{label_width}}'
        for p in problems:
            if not gaps[m][p]:
                cell = 'n/a'
            else:
                cell = (f'{fmt_gap(np.median(gaps[m][p]), tex=False)}  '
                        f'[{100 * np.mean(successes[m][p]):.0f}%, {len(gaps[m][p])}/{n_seeds}]')
            row += f'{cell:>{col_width}}'
        print(row)

    if missing:
        print(f'\n{len(missing)} run(s) not yet completed, e.g.: {missing[:5]}')

    tex = build_latex_table(methods, problems, gaps, q_recoveries)
    tex_path = results_dir / f'{config_stem}.tex'
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(tex_path, 'w') as fh:
        fh.write(tex)
    print(f'\nLaTeX table written to {tex_path}')


if __name__ == '__main__':
    main()
