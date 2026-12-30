"""Per-property SST/Pyr interaction analysis with CR1-style and wild-bootstrap inference.

Import run_property_analysis from a notebook or run this module with --input/--output.
Input columns: correlation_r, mouse_id, cell_type, and configured FR properties.
Optional recording_id/path columns identify exclusions and influential recordings.
No recording is averaged and no influential observation is automatically removed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests


PRIMARY_PROPERTIES = {
    'mean_fr': {'primary_transform': 'raw', 'centering': 'mean', 'allow_log1p': True},
    'fr_sd': {'primary_transform': 'raw', 'centering': 'mean', 'allow_log1p': True},
    # CV is unitless. Centering gives the SST main effect a typical-CV reference;
    # it does not change fitted values, the interaction estimate, or its p-value.
    'fr_cv': {'primary_transform': 'raw', 'centering': 'median', 'allow_log1p': True},
    'cv_isi': {'primary_transform': 'raw', 'centering': 'median', 'allow_log1p': True},
}
COLORS = {'SST': '#1f77b4', 'Pyr': '#d62728'}
LABELS = {
    'mean_fr': 'Mean FR (Hz)', 'fr_sd': 'FR SD (Hz)',
    'fr_cv': 'FR CV (unitless)', 'cv_isi': 'ISI CV (unitless)',
}
FORMULA = "fisher_z ~ C(cell_type, Treatment(reference='Pyr')) * x_primary"
COVARIANCE_LABEL = 'cluster-robust / CR1-style covariance'
DEFAULT_BOOTSTRAP_PYTHON = (
    Path.home() / '.codex' / 'analysis-envs' / 'sst_pyr_properties' /
    ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
)


class Artifacts:
    """Track every created file, including timestamped replacements for locked files."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.files = []

    def write(self, relative, writer, role, prop=''):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            writer(path)
        except PermissionError:
            path = path.with_name(path.stem + '__' + pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f') + path.suffix)
            warnings.warn(f'Output was locked; current result saved to {path}')
            writer(path)
        self.files.append({'path': str(path), 'relative_path': str(path.relative_to(self.root)),
                           'role': role, 'property': prop})
        return path

    def csv(self, table, name, prop=''):
        return self.write(name, lambda p: table.to_csv(p, index=False), 'table', prop)

    def text(self, text, name, prop=''):
        return self.write(name, lambda p: p.write_text(text, encoding='utf-8'), 'text', prop)

    def figure(self, figure, stem, prop):
        for extension in ['png', 'pdf']:
            self.write(f'{prop}/{stem}.{extension}',
                       lambda p: figure.savefig(p, dpi=300, bbox_inches='tight'), 'figure', prop)
        plt.close(figure)

    def manifest(self):
        rows = []
        for item in self.files:
            path = Path(item['path'])
            rows.append({**item, 'bytes': path.stat().st_size,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        # Manifest entries list themselves without self-referential hashes.
        for name in ['manifest.csv', 'manifest.json']:
            rows.append({'path': str(self.root / name), 'relative_path': name,
                         'role': 'manifest', 'property': '', 'bytes': None, 'sha256': None})
        pd.DataFrame(rows).to_csv(self.root / 'manifest.csv', index=False)
        (self.root / 'manifest.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        return pd.DataFrame(rows)


def prepare_outcome(df):
    """Fisher-transform without clipping; invalid/boundary r is reported downstream."""
    required = {'correlation_r', 'mouse_id', 'cell_type'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing required columns: {sorted(required-set(df.columns))}')
    d = df.copy().reset_index(drop=True)
    d['_input_row'] = np.arange(len(d))
    if 'recording_id' not in d:
        d['recording_id'] = d['_input_row'].map(lambda i: f'input_row_{i}')
    if 'path' not in d:
        d['path'] = ''
    d['correlation_r'] = pd.to_numeric(d['correlation_r'], errors='coerce')
    with np.errstate(divide='ignore', invalid='ignore'):
        d['fisher_z'] = np.arctanh(d['correlation_r'])
    return d


def clean_property(df, prop):
    """Return usable rows and one audit row per excluded recording, with all reasons."""
    if prop not in df:
        raise ValueError(f'Missing property column: {prop}')
    d = df.copy()
    d[prop] = pd.to_numeric(d[prop], errors='coerce')
    reasons = [[] for _ in range(len(d))]
    rules = {
        'missing_or_nonfinite_correlation': ~np.isfinite(d.correlation_r),
        'correlation_outside_minus1_plus1': d.correlation_r.abs() > 1,
        'boundary_correlation_infinite_fisher_z': d.correlation_r.abs() == 1,
        'missing_or_nonfinite_fisher_z': ~np.isfinite(d.fisher_z),
        'missing_mouse_id': d.mouse_id.isna() | d.mouse_id.astype(str).str.strip().eq(''),
        'missing_or_unknown_cell_type': ~d.cell_type.isin(['Pyr', 'SST']),
        'missing_or_nonfinite_property': ~np.isfinite(d[prop]),
    }
    for reason, mask in rules.items():
        for idx in np.flatnonzero(mask.to_numpy()):
            reasons[idx].append(reason)
    excluded = d.loc[[bool(r) for r in reasons], ['_input_row', 'recording_id', 'path', 'cell_type', 'mouse_id', 'correlation_r', prop]].copy()
    excluded['property'] = prop
    excluded['exclusion_reasons'] = ['; '.join(r) for r in reasons if r]
    kept = d.loc[[not r for r in reasons]].copy().reset_index(drop=True)
    kept['mouse_id'] = kept.mouse_id.astype(str).str.strip()
    kept['cell_type'] = pd.Categorical(kept.cell_type, categories=['Pyr', 'SST'])
    return kept, excluded


def describe_property(d, prop, overlap_threshold=.5, imbalance_ratio=5., max_cluster_share=.25):
    ranges = d.groupby('cell_type', observed=True)[prop].agg(['min', 'max'])
    shared_low = float(ranges['min'].max())
    shared_high = float(ranges['max'].min())
    union_span = float(d[prop].max()-d[prop].min())
    overlap_span_fraction = max(0., shared_high-shared_low)/union_span if union_span > 0 else 0.
    in_overlap = d[prop].between(shared_low, shared_high) if shared_high >= shared_low else pd.Series(False, index=d.index)
    coverage = {kind: float(in_overlap.loc[d.cell_type == kind].mean()) for kind in ['Pyr', 'SST']}
    poor = shared_high <= shared_low or overlap_span_fraction < overlap_threshold or min(coverage.values()) < overlap_threshold
    clusters = d.groupby('mouse_id', observed=True).size()
    ratio = float(clusters.max()/clusters.min())
    share = float(clusters.max()/clusters.sum())
    severe = ratio > imbalance_ratio or share > max_cluster_share
    context = dict(shared_range_low=shared_low, shared_range_high=shared_high,
                   overlap_span_fraction=overlap_span_fraction, inadequate_overlap=bool(poor),
                   overlap_fraction_Pyr=coverage['Pyr'], overlap_fraction_SST=coverage['SST'],
                   cluster_size_ratio=ratio, largest_cluster_fraction=share,
                   severe_cluster_imbalance=bool(severe))
    rows = []
    for label, group in [('overall', d), ('Pyr', d.loc[d.cell_type == 'Pyr']), ('SST', d.loc[d.cell_type == 'SST'])]:
        x = group[prop]
        rows.append(dict(property=prop, population=label, recordings=len(group), mice=group.mouse_id.nunique(),
                         mean=x.mean(), SD=x.std(ddof=1), median=x.median(), IQR=x.quantile(.75)-x.quantile(.25),
                         min=x.min(), max=x.max(), proportion_zero=x.eq(0).mean(), skewness=x.skew(),
                         overall_mean=d[prop].mean(), overall_median=d[prop].median(), **context))
    return pd.DataFrame(rows), context


def candidate_variables(d, prop, allow_log1p=True):
    out = d.copy()
    forms = ['raw']
    if allow_log1p and d[prop].ge(0).all():
        forms.append('log1p')
    for form in forms:
        x = d[prop] if form == 'raw' else np.log1p(d[prop])
        out[f'x_{form}'] = x
        out[f'x_{form}_centered_mean'] = x-x.mean()
        out[f'x_{form}_centered_median'] = x-x.median()
    return out, forms


def fit_interaction(d, prop, transform, centering):
    if transform not in {'raw', 'log1p'} or centering not in {'none', 'mean', 'median'}:
        raise ValueError('Use raw/log1p transforms and none/mean/median centering.')
    if transform == 'log1p' and not d[prop].ge(0).all():
        raise ValueError('This analysis permits log1p only for nonnegative properties.')
    out = d.copy()
    x = out[prop] if transform == 'raw' else np.log1p(out[prop])
    center = 0. if centering == 'none' else float(x.mean() if centering == 'mean' else x.median())
    out['x_primary'] = x-center
    model = smf.ols(FORMULA, data=out, missing='raise')
    if np.linalg.matrix_rank(model.exog) != model.exog.shape[1]:
        raise ValueError(f'{prop}/{transform}: rank-deficient interaction model.')
    fit = model.fit(cov_type='cluster', cov_kwds={'groups': out.mouse_id,
                    'use_correction': True, 'df_correction': True}, use_t=True)
    df_used = float(fit.df_resid_inference)
    if df_used != out.mouse_id.nunique()-1:
        raise AssertionError('Unexpected cluster-t reference degrees of freedom.')
    terms = {
        'sst_main': next(k for k in fit.params.index if '[T.SST]' in k and ':' not in k),
        'pyr_slope': 'x_primary',
        'interaction': next(k for k in fit.params.index if '[T.SST]' in k and ':x_primary' in k),
    }
    info = dict(transform=transform, centering=centering, center_transformed=center,
                reference_original_units=float(center if transform == 'raw' else np.expm1(center)),
                df_used=df_used, covariance_label=COVARIANCE_LABEL)
    rows = []
    for role, term in terms.items():
        ci = fit.conf_int().loc[term]
        rows.append(dict(property=prop, role=role, term=term, estimate=float(fit.params[term]),
                         clustered_SE=float(fit.bse[term]), CI95_low=float(ci.iloc[0]), CI95_high=float(ci.iloc[1]),
                         t_statistic=float(fit.tvalues[term]), df_used=df_used, p_raw=float(fit.pvalues[term]), **{k:v for k,v in info.items() if k!='df_used'}))
    return {'fit': fit, 'data': out, 'effects': pd.DataFrame(rows), 'info': info, 'terms': terms}


def _wild_worker(input_path, output_path):
    """Run the maintained package's null-imposed, two-sided WCR11 bootstrap."""
    from wildboottest.wildboottest import wildboottest
    data = np.load(input_path, allow_pickle=False)
    names = data['names'].tolist()
    model = sm.OLS(data['y'], pd.DataFrame(data['X'], columns=names))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = wildboottest(model, B=int(data['draws']), cluster=data['cluster'],
            param=str(data['term'].item()), weights_type='webb', impose_null=True,
            bootstrap_type='11', seed=int(data['seed']), adj=True, cluster_adj=True,
            parallel=False, show=False)
    p = float(result.loc[str(data['term'].item()), 'p-value'])
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f'Invalid bootstrap p-value: {p}')
    payload = dict(p=p, draws=int(data['draws']), seed=int(data['seed']), status='completed',
                   package='wildboottest', package_version=importlib.metadata.version('wildboottest'),
                   algorithm='null-imposed WCR11; Webb six-point weights; two-sided',
                   warnings=[str(w.message) for w in caught])
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding='utf-8')


def wild_cluster_p(fitted, draws=9999, seed=20260909, python=None):
    if draws < 9999:
        raise ValueError('At least 9,999 wild-bootstrap draws are required.')
    # A separate interpreter is optional. It avoids changing an existing analysis
    # environment when wildboottest/Numba has incompatible dependency versions.
    # Failure is explicitly reported as unavailable, never replaced by CR1 p-values.
    python = str(python or sys.executable)
    fit = fitted['fit']
    with tempfile.TemporaryDirectory(prefix='sst_pyr_wild_') as tmp:
        source = Path(tmp)/'input.npz'
        target = Path(tmp)/'result.json'
        np.savez(source, X=fit.model.exog, y=fit.model.endog, names=np.array(fit.model.exog_names),
                 cluster=pd.factorize(fitted['data'].mouse_id, sort=True)[0],
                 term=fitted['terms']['interaction'], draws=int(draws), seed=int(seed))
        try:
            env = dict(os.environ, NUMBA_NUM_THREADS='2', OMP_NUM_THREADS='2')
            run = subprocess.run([python, str(Path(__file__).resolve()), '--wild-worker', str(source), str(target)],
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=600, env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if run.returncode != 0 or not target.exists():
                raise RuntimeError((run.stderr or run.stdout or 'No bootstrap output')[-3000:])
            return json.loads(target.read_text(encoding='utf-8'))
        except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
            message = f'Wild-cluster bootstrap unavailable: {exc}. Install wildboottest with compatible NumPy/Numba or set bootstrap_python.'
            warnings.warn(message)
            return dict(p=np.nan, draws=draws, seed=seed, status='unavailable', algorithm='not run', warnings=[message])


def influence_diagnostics(fitted, prop):
    fit = fitted['fit']
    # These are conventional observation-level OLS influence diagnostics, not
    # cluster-deletion influence measures and not a rule for removing observations.
    influence = fit.get_influence()
    d = fitted['data']
    out = d[['_input_row', 'recording_id', 'path', 'mouse_id', 'cell_type', prop, 'x_primary']].copy()
    out['fitted_z'] = np.asarray(fit.fittedvalues)
    out['residual_z'] = np.asarray(fit.resid)
    out['leverage'] = influence.hat_matrix_diag
    out['cooks_distance'] = influence.cooks_distance[0]
    out['leverage_threshold'] = 2*fit.model.exog.shape[1]/len(d)
    out['cooks_threshold'] = 4/len(d)
    out['high_leverage'] = out.leverage > out.leverage_threshold
    out['high_cooks_distance'] = out.cooks_distance > out.cooks_threshold
    return out


def prediction_grid(fitted, context, n=200):
    if context['shared_range_high'] <= context['shared_range_low']:
        return pd.DataFrame(columns=['cell_type', 'x_original', 'x_primary', 'predicted_z', 'CI95_low_z', 'CI95_high_z', 'predicted_r', 'CI95_low_r', 'CI95_high_r'])
    original = np.linspace(context['shared_range_low'], context['shared_range_high'], n)
    info = fitted['info']
    x = original if info['transform'] == 'raw' else np.log1p(original)
    grid = pd.DataFrame({'cell_type': np.repeat(['Pyr', 'SST'], n),
                         'x_original': np.tile(original, 2), 'x_primary': np.tile(x-info['center_transformed'], 2)})
    fit = fitted['fit']
    design = np.asarray(patsy.build_design_matrices([fit.model.data.design_info], grid)[0])
    estimate = design @ fit.params.to_numpy()
    variance = np.einsum('ij,jk,ik->i', design, fit.cov_params().to_numpy(), design)
    half = stats.t.ppf(.975, info['df_used'])*np.sqrt(np.maximum(variance, 0))
    grid['predicted_z'], grid['CI95_low_z'], grid['CI95_high_z'] = estimate, estimate-half, estimate+half
    for name in ['predicted', 'CI95_low', 'CI95_high']:
        grid[name+'_r'] = np.tanh(grid[name+'_z'])
    return grid


def form_cross_validation(d, prop, forms, centering):
    predictions, failures = [], []
    for form in forms:
        for mouse in sorted(d.mouse_id.unique()):
            train, test = d.loc[d.mouse_id != mouse], d.loc[d.mouse_id == mouse]
            try:
                fitted = fit_interaction(train, prop, form, centering)
                test = test.copy()
                x = test[prop] if form == 'raw' else np.log1p(test[prop])
                test['x_primary'] = x-fitted['info']['center_transformed']
                predicted = np.asarray(fitted['fit'].predict(test))
                for (_, row), value in zip(test.iterrows(), predicted):
                    predictions.append(dict(property=prop, transform=form, held_out_mouse=mouse,
                        recording_id=row.recording_id, observed_z=row.fisher_z, predicted_z=value,
                        observed_r=row.correlation_r, predicted_r=np.tanh(value),
                        training_center=fitted['info']['center_transformed'], squared_error_z=(row.fisher_z-value)**2))
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures.append(dict(property=prop, transform=form, held_out_mouse=mouse, error=str(exc)))
    pred = pd.DataFrame(predictions)
    rows = []
    for form in forms:
        g = pred.loc[pred['transform'] == form] if len(pred) else pd.DataFrame()
        complete = len(g) == len(d)
        rows.append(dict(property=prop, transform=form, label='descriptive support for functional form',
                         n_predictions=len(g), n_recordings_expected=len(d), all_folds_completed=complete,
                         pooled_RMSE_z=float(np.sqrt(g.squared_error_z.mean())) if complete else np.nan,
                         equal_mouse_RMSE_z=float(np.sqrt(g.groupby('held_out_mouse').squared_error_z.mean().mean())) if complete else np.nan))
    return pred, pd.DataFrame(rows), pd.DataFrame(failures, columns=['property', 'transform', 'held_out_mouse', 'error'])


def run_one_property(prepared, prop, config, artifacts, bootstrap_draws=9999,
                     seed=20260909, bootstrap_python=None, cv=True, overlap_threshold=.5):
    # Save exclusions even if model fitting subsequently fails.
    d, excluded = clean_property(prepared, prop)
    artifacts.csv(excluded, f'{prop}/exclusions.csv', prop)
    print(f'{prop}: {len(d)} recordings retained; {len(excluded)} excluded (every excluded row is in exclusions.csv).', flush=True)
    if d.empty or set(d.cell_type.dropna()) != {'Pyr', 'SST'}:
        raise ValueError(f'{prop}: both groups need usable recordings; see exclusion audit.')
    if d.mouse_id.nunique() < 3 or len(d) <= 4:
        raise ValueError(f'{prop}: insufficient recordings or mouse clusters; see exclusion audit.')
    description, context = describe_property(d, prop, overlap_threshold)
    artifacts.csv(description, f'{prop}/descriptive_statistics.csv', prop)
    candidates, forms = candidate_variables(d, prop, config.get('allow_log1p', True))
    artifacts.csv(candidates, f'{prop}/candidate_variables.csv', prop)
    if config['primary_transform'] not in forms:
        raise ValueError(f'{prop}: chosen primary transform is unavailable. Allowed: {forms}')
    primary = fit_interaction(candidates, prop, config['primary_transform'], config['centering'])
    diagnostics = influence_diagnostics(primary, prop)
    artifacts.csv(diagnostics, f'{prop}/observation_diagnostics.csv', prop)
    influential = diagnostics.loc[diagnostics.high_leverage | diagnostics.high_cooks_distance]
    artifacts.csv(influential, f'{prop}/influential_recordings.csv', prop)
    artifacts.csv(primary['data'], f'{prop}/primary_model_input.csv', prop)
    artifacts.csv(primary['effects'], f'{prop}/primary_effects.csv', prop)
    artifacts.text(primary['fit'].summary().as_text(), f'{prop}/primary_model_summary.txt', prop)
    grid = prediction_grid(primary, context)
    artifacts.csv(grid, f'{prop}/primary_prediction_grid.csv', prop)
    centering_rows, sensitivities, sensitivity_effects = [], {}, []
    for form in forms:
        reference = fit_interaction(d, prop, form, 'none')
        for centering in ['none', 'mean', 'median']:
            fit = reference if centering == 'none' else fit_interaction(d, prop, form, centering)
            a = fit['effects'].set_index('role').loc['interaction']
            b = reference['effects'].set_index('role').loc['interaction']
            passed = (np.allclose(fit['fit'].fittedvalues, reference['fit'].fittedvalues, rtol=1e-9, atol=1e-10)
                      and np.isclose(a.estimate, b.estimate, rtol=1e-8, atol=1e-10)
                      and np.isclose(a.p_raw, b.p_raw, rtol=1e-8, atol=1e-10))
            centering_rows.append(dict(property=prop, transform=form, centering=centering,
                reference_original_units=fit['info']['reference_original_units'], interaction=a.estimate,
                interaction_p_raw=a.p_raw, max_fitted_difference=float(np.max(np.abs(fit['fit'].fittedvalues-reference['fit'].fittedvalues))),
                centering_invariance_verified=passed))
            if not passed:
                warnings.warn(f'{prop}/{form}: numerical centering invariance check failed.')
        if form != config['primary_transform']:
            alt = fit_interaction(d, prop, form, config['centering'])
            sensitivities[form] = alt
            sensitivity_effects.append(alt['effects'])
            artifacts.text(alt['fit'].summary().as_text(), f'{prop}/sensitivity_{form}_summary.txt', prop)
    centers = pd.DataFrame(centering_rows)
    artifacts.csv(centers, f'{prop}/centering_invariance.csv', prop)
    sensitivity_table = pd.concat(sensitivity_effects, ignore_index=True) if sensitivity_effects else primary['effects'].iloc[:0].copy()
    artifacts.csv(sensitivity_table, f'{prop}/sensitivity_results.csv', prop)
    bootstrap = wild_cluster_p(primary, bootstrap_draws, seed, bootstrap_python)
    artifacts.text(json.dumps(bootstrap, indent=2), f'{prop}/wild_bootstrap.json', prop)
    messages = []
    if context['inadequate_overlap']:
        messages.append('Inadequate overlap under configured descriptive threshold; interpret interaction cautiously.')
    if context['severe_cluster_imbalance']:
        messages.append('Severe cluster imbalance: largest/smallest size >5 or largest cluster >25% of recordings.')
    if len(influential):
        messages.append(f'{len(influential)} recordings flagged by leverage >2p/n or Cook distance >4/n; none removed.')
    if bootstrap['status'] != 'completed':
        messages.extend(bootstrap['warnings'])
    if not d[prop].ge(0).all() and config.get('allow_log1p', True):
        messages.append('log1p disabled because the property contains negative values.')
    effects = primary['effects'].set_index('role')
    row = dict(property=prop, **primary['info'], n_records=len(d), n_mice=d.mouse_id.nunique(),
               n_excluded=len(excluded), **context, wild_bootstrap_interaction_p=bootstrap['p'],
               bootstrap_draws=bootstrap_draws, bootstrap_seed=seed, bootstrap_status=bootstrap['status'],
               n_high_leverage=int(diagnostics.high_leverage.sum()), n_high_cooks=int(diagnostics.high_cooks_distance.sum()),
               warnings=' | '.join(messages))
    for kind in ['Pyr', 'SST']:
        g = d.loc[d.cell_type == kind]
        row[f'n_records_{kind}'], row[f'n_mice_{kind}'] = len(g), g.mouse_id.nunique()
    for role in ['sst_main', 'pyr_slope', 'interaction']:
        for metric in ['estimate', 'clustered_SE', 'CI95_low', 'CI95_high', 't_statistic', 'df_used', 'p_raw']:
            row[f'{role}_{metric}'] = effects.loc[role, metric]
    if cv:
        cv_pred, cv_table, cv_errors = form_cross_validation(d, prop, forms, config['centering'])
        artifacts.csv(cv_pred, f'{prop}/form_cv_predictions.csv', prop)
        artifacts.csv(cv_table, f'{prop}/form_cv_summary.csv', prop)
        artifacts.csv(cv_errors, f'{prop}/form_cv_failed_folds.csv', prop)
        if len(cv_errors):
            row['warnings'] += ' | Some descriptive cross-validation folds failed; RMSE withheld for incomplete forms.'
    else:
        cv_table = pd.DataFrame()
    return dict(property=prop, data=d, config=config, description=description, context=context,
                candidates=candidates, forms=forms, primary=primary, sensitivity=sensitivities,
                sensitivity_table=sensitivity_table, centering=centers, diagnostics=diagnostics,
                prediction_grid=grid, bootstrap=bootstrap, result=row, cv=cv_table, exclusions=excluded)


def _axis_style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.15)
    ax.set_axisbelow(True)


def plot_distributions(result, artifacts):
    prop, d = result['property'], result['data']
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), layout='constrained')
    bins = np.histogram_bin_edges(d[prop], bins=20)
    rng = np.random.default_rng(314159)
    for pos, kind in enumerate(['Pyr', 'SST']):
        values = d.loc[d.cell_type == kind, prop].to_numpy()
        axes[0].hist(values, bins=bins, density=True, alpha=.3, color=COLORS[kind], label=f'{kind} (n={len(values)})')
        if len(values) > 2 and np.std(values) > 0:
            x = np.linspace(values.min(), values.max(), 200)
            axes[0].plot(x, stats.gaussian_kde(values)(x), color=COLORS[kind])
        sorted_x = np.sort(values)
        axes[1].step(sorted_x, np.arange(1, len(values)+1)/len(values), where='post', color=COLORS[kind], label=kind)
        axes[2].boxplot(values, positions=[pos], widths=.4, showfliers=False,
                        medianprops={'color':'black'}, boxprops={'color':COLORS[kind]}, whiskerprops={'color':COLORS[kind]}, capprops={'color':COLORS[kind]})
        axes[2].scatter(pos+rng.uniform(-.12, .12, len(values)), values, color=COLORS[kind], s=15, alpha=.65)
    for ax in axes[:2]:
        ax.axvline(d[prop].mean(), color='black', linestyle='--', linewidth=1, label='Overall mean')
        ax.axvline(d[prop].median(), color='gray', linestyle=':', linewidth=1.5, label='Overall median')
        ax.set_xlabel(LABELS.get(prop, prop))
    axes[0].set_ylabel('Density'); axes[1].set_ylabel('Empirical cumulative probability')
    axes[2].set_xticks([0, 1], ['Pyr', 'SST']); axes[2].set_ylabel(LABELS.get(prop, prop))
    axes[0].legend(fontsize=8)
    for ax in axes: _axis_style(ax)
    fig.suptitle(f'{LABELS.get(prop, prop)} | overall mean={d[prop].mean():.3g}; median={d[prop].median():.3g}')
    artifacts.figure(fig, 'distribution', prop)


def plot_functional_form(result, artifacts):
    d, prop = result['data'], result['property']
    fig, axes = plt.subplots(1, len(result['forms']), figsize=(6.5*len(result['forms']), 4.8), squeeze=False, layout='constrained')
    for ax, form in zip(axes[0], result['forms']):
        for kind in ['Pyr', 'SST']:
            g = d.loc[d.cell_type == kind]
            x = g[prop].to_numpy() if form == 'raw' else np.log1p(g[prop].to_numpy())
            y = g.fisher_z.to_numpy()
            ax.scatter(x, y, color=COLORS[kind], s=19, alpha=.55)
            ax.plot(x, np.full(len(x), .025 if kind == 'Pyr' else .065), '|', color=COLORS[kind],
                    transform=ax.get_xaxis_transform(), alpha=.45)
            if np.unique(x).size > 1:
                line = stats.linregress(x, y); grid = np.linspace(x.min(), x.max(), 150)
                ax.plot(grid, line.intercept+line.slope*grid, color=COLORS[kind], label=f'{kind} OLS')
                curve = lowess(y, x, frac=.65, it=0, return_sorted=True)
                ax.plot(curve[:,0], curve[:,1], '--', color=COLORS[kind], label=f'{kind} LOWESS')
        for value in [result['context']['shared_range_low'], result['context']['shared_range_high']]:
            if form == 'raw' or value >= 0:
                ax.axvline(value if form == 'raw' else np.log1p(value), color='gray', linestyle=':', linewidth=1)
        ax.set(xlabel=LABELS.get(prop, prop) if form == 'raw' else f'log1p({LABELS.get(prop, prop)})', ylabel='Fisher-z calcium–FR correlation', title=form)
        ax.legend(fontsize=8); _axis_style(ax)
    fig.suptitle('Functional form: solid OLS, dashed LOWESS; dotted boundaries mark shared range')
    artifacts.figure(fig, 'functional_form', prop)


def plot_primary(result, artifacts, correlation_units=False):
    prop, row = result['property'], result['result']
    d, grid = result['primary']['data'], result['prediction_grid']
    fig, ax = plt.subplots(figsize=(8.3, 6.1))
    suffix = 'r' if correlation_units else 'z'
    for kind in ['Pyr', 'SST']:
        g = d.loc[d.cell_type == kind]
        ax.scatter(g.x_primary, g.correlation_r if correlation_units else g.fisher_z,
                   color=COLORS[kind], s=23, alpha=.6, label=f'{kind} (n={len(g)})')
        curve = grid.loc[grid.cell_type == kind]
        if len(curve):
            ax.plot(curve.x_primary, curve['predicted_'+suffix], color=COLORS[kind], linewidth=2)
            ax.fill_between(curve.x_primary, curve['CI95_low_'+suffix], curve['CI95_high_'+suffix], color=COLORS[kind], alpha=.18)
    if grid.empty:
        ax.text(.5, .5, 'No shared observed range: fitted lines withheld', transform=ax.transAxes, ha='center')
    bootstrap_p = row['wild_bootstrap_interaction_p']
    wild_label = f'{bootstrap_p:.3g}' if np.isfinite(bootstrap_p) else 'unavailable (see warning)'
    text = (f'SST − Pyr interaction = {row["interaction_estimate"]:+.3g}\n'
            f'95% CI [{row["interaction_CI95_low"]:+.3g}, {row["interaction_CI95_high"]:+.3g}]\n'
            f'Raw p={row["interaction_p_raw"]:.3g}; Holm p={row["interaction_p_holm"]:.3g}\n'
            f'Wild-cluster-bootstrap p={wild_label}')
    ax.text(.02, .98, text, transform=ax.transAxes, va='top', fontsize=9, bbox={'facecolor':'white', 'alpha':.88, 'edgecolor':'.8'})
    xlabel = LABELS.get(prop, prop) if row['transform'] == 'raw' else f'log1p({LABELS.get(prop, prop)})'
    ax.set_xlabel(f'{xlabel}, centered at {row["centering"]} ({row["center_transformed"]:.3g})')
    ax.set_ylabel('Calcium–FR Pearson r' if correlation_units else 'Fisher-z calcium–FR correlation')
    ax.legend(loc='lower right', fontsize=9); _axis_style(ax)
    title = f'{LABELS.get(prop, prop)} | primary SST × property interaction'
    subtitle = ('Fitting/inference used Fisher-z; predictions back-transformed with tanh' if correlation_units else 'Fitting/inference on Fisher-z scale')
    fig.suptitle(title, y=.98)
    ax.set_title(subtitle+'\nPointwise 95% cluster-robust t bands; lines only within shared range', fontsize=9, pad=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    artifacts.figure(fig, 'primary_interaction_correlation' if correlation_units else 'primary_interaction_fisher_z', prop)


def plot_diagnostics(result, artifacts):
    d, prop = result['diagnostics'], result['property']
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    for kind in ['Pyr', 'SST']:
        g = d.loc[d.cell_type == kind]; color = COLORS[kind]
        axes[0,0].scatter(g.fitted_z, g.residual_z, s=20, color=color, alpha=.65, label=kind)
        axes[0,1].scatter(g.x_primary, g.residual_z, s=20, color=color, alpha=.65)
        axes[1,0].scatter(g._input_row, g.leverage, s=20, color=color, alpha=.7)
        axes[1,1].scatter(g._input_row, g.cooks_distance, s=20, color=color, alpha=.7)
    axes[0,0].set(xlabel='Fitted Fisher z', ylabel='Residual'); axes[0,0].legend()
    axes[0,1].set(xlabel='x_primary', ylabel='Residual')
    for ax in axes[0]:ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    axes[1,0].axhline(d.leverage_threshold.iloc[0], color='gray', linestyle='--')
    axes[1,1].axhline(d.cooks_threshold.iloc[0], color='gray', linestyle='--')
    axes[1,0].set(xlabel='Original input row', ylabel='OLS leverage (flag: >2p/n)')
    axes[1,1].set(xlabel='Original input row', ylabel="OLS Cook's distance (flag: >4/n)")
    for ax in axes.flat:_axis_style(ax)
    fig.suptitle(f'{LABELS.get(prop, prop)} diagnostics | observation-level influence; no automatic deletion')
    artifacts.figure(fig, 'diagnostics', prop)


def interpretation(result):
    r = result['result']
    decision = 'did' if r['interaction_p_holm'] < .05 else 'did not'
    return (f'The association between {LABELS.get(r["property"], r["property"])} and recording-level calcium–FR correlation '
            f'{decision} differ between SST and Pyr recordings (SST × {r["property"]} interaction on the Fisher-z scale '
            f'= {r["interaction_estimate"]:.4g}, 95% CI [{r["interaction_CI95_low"]:.4g}, {r["interaction_CI95_high"]:.4g}], '
            f'raw p = {r["interaction_p_raw"]:.4g}, Holm-adjusted p = {r["interaction_p_holm"]:.4g}). '
            'This tests whether the FR-property dependence of correlation strength differs by cell type; '
            'it does not by itself establish a difference in calcium-signal gain, a complete calcium–FR transfer function, '
            'or a cellular mechanism. The did/did-not wording uses the primary Holm-adjusted 0.05 threshold; '
            'nonsignificance does not establish equivalence.')


def transformation_summary(result):
    r = result['result']
    lines = [interpretation(result), '',
        'Raw versus log1p is a choice about the functional form of the property–correlation association, not whether the predictor is normally distributed.',
        'Raw x is generally preferable if Fisher-z versus raw x appears roughly linear and original units are meaningful.',
        'log1p(x) may be preferable only for a nonnegative, strongly right-skewed/long-tailed property whose association appears more nearly linear on the log scale.',
        'If both forms are plausible, treat the non-primary form as a sensitivity analysis. Do not choose by the smallest interaction p-value.',
        'Mean versus median centering changes the reference point for the SST main effect, not fitted values or the SST:x interaction.',
        'For log1p, the mean center is the mean of log1p(x); its original-unit reference is expm1(that mean), not the raw mean.',
        f'Configured primary form: {r["transform"]}, {r["centering"]} centered; original-unit reference={r["reference_original_units"]:.6g}.',
        'Descriptive SD uses ddof=1. Predictor normality is not tested. Centering invariance is checked numerically.',
        'Pointwise bands use the fitted clustered covariance and cluster-t reference; they are not simultaneous or prediction intervals.',
        f'Wild-bootstrap status: {r["bootstrap_status"]}; p={r["wild_bootstrap_interaction_p"]}; draws={r["bootstrap_draws"]}.',
        'Warnings: '+(r['warnings'] or 'none'), '', result['description'].to_string(index=False)]
    if len(result['cv']):
        lines.extend(['', 'Descriptive support for functional form (not a hypothesis test or sole selection rule):', result['cv'].to_string(index=False)])
    return '\n'.join(lines)


def _numeric_result(fitted):
    """Pickle-safe fitted result: explicit design avoids formula evaluation on reload."""
    fit = fitted['fit']
    model = sm.OLS(fit.model.endog, pd.DataFrame(fit.model.exog, columns=fit.model.exog_names))
    result = model.fit(cov_type='cluster', cov_kwds={'groups': fitted['data'].mouse_id.to_numpy(),
                       'use_correction': True, 'df_correction': True}, use_t=True)
    if not np.allclose(result.cov_params(), fit.cov_params()):
        raise AssertionError('Serialization model covariance changed.')
    return result


def write_workbook(path, sheets):
    # XlsxWriter is a pure-Python optional output dependency; installation command
    # is recorded in the notebook. A missing engine raises rather than skipping Excel.
    with pd.ExcelWriter(path, engine='xlsxwriter') as writer:
        book = writer.book
        header = book.add_format({'bold': True, 'bg_color':'#1f77b4', 'font_color':'white', 'text_wrap':True})
        body = book.add_format({'valign':'top', 'num_format':'0.0000'})
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes(1, 1)
            if len(table.columns):
                sheet.autofilter(0, 0, len(table), len(table.columns)-1)
            sheet.set_row(0, 42)
            for i, column in enumerate(table.columns):
                sheet.write(0, i, column, header)
                width = min(48, max(14, len(str(column))+2))
                sheet.set_column(i, i, width, body)


def run_property_analysis(df, output_dir, properties=None, bootstrap_draws=9999,
                          seed=20260909, bootstrap_python=None, cv=True, overlap_threshold=.5):
    """Run one primary test per configured property; Holm applies only to those tests."""
    properties = copy.deepcopy(PRIMARY_PROPERTIES if properties is None else properties)
    if not properties:
        raise ValueError('At least one primary property is required.')
    if bootstrap_draws < 9999:
        raise ValueError('At least 9,999 wild-bootstrap draws are required.')
    artifacts = Artifacts(output_dir)
    prepared = prepare_outcome(df)
    config = dict(properties=properties, bootstrap_draws=bootstrap_draws, seed=seed,
                  bootstrap_python=str(bootstrap_python or sys.executable), cv=cv, overlap_threshold=overlap_threshold,
                  primary_holm_family=list(properties), outcome='atanh(correlation_r); no boundary clipping',
                  formula=FORMULA, covariance=COVARIANCE_LABEL, cluster='mouse_id (cage + animal)',
                  pointwise_CI_reference='t with G-1 df', bootstrap='WCR11, null imposed, Webb weights, two-sided',
                  overlap_rule='shared span/union span and fraction of each population in shared range must meet threshold',
                  severe_imbalance_rule='max/min cluster size >5 OR largest cluster share >0.25',
                  leverage_rule='>2p/n', cooks_rule='>4/n', inference_alpha=.05)
    artifacts.text(json.dumps(config, indent=2), 'analysis_config.json')
    artifacts.csv(prepared, 'input_with_fisher_z.csv')
    results = {}
    with plt.rc_context({'font.family':'Arial', 'font.size':10, 'axes.titlesize':11,
                         'axes.labelsize':11, 'pdf.fonttype':42, 'ps.fonttype':42}):
        for i, (prop, settings) in enumerate(properties.items()):
            results[prop] = run_one_property(prepared, prop, settings, artifacts,
                bootstrap_draws=bootstrap_draws, seed=seed+i, bootstrap_python=bootstrap_python,
                cv=cv, overlap_threshold=overlap_threshold)
        raw_p = [r['result']['interaction_p_raw'] for r in results.values()]
        adjusted = multipletests(raw_p, method='holm')[1]
        for result, p_adjusted in zip(results.values(), adjusted):
            result['result']['interaction_p_holm'] = float(p_adjusted)
            result['result']['significant_raw_05'] = result['result']['interaction_p_raw'] < .05
            result['result']['significant_holm_05'] = p_adjusted < .05
            for plotter in [plot_distributions, plot_functional_form, plot_primary, plot_diagnostics]:
                plotter(result, artifacts)
            plot_primary(result, artifacts, correlation_units=True)
            artifacts.text(transformation_summary(result), f'{result["property"]}/interpretation_and_transform_guidance.txt', result['property'])
    primary = pd.DataFrame([r['result'] for r in results.values()])
    sensitivity = pd.concat([r['sensitivity_table'] for r in results.values()], ignore_index=True)
    descriptions = pd.concat([r['description'] for r in results.values()], ignore_index=True)
    exclusions = pd.concat([r['exclusions'] for r in results.values()], ignore_index=True)
    effects = pd.concat([r['primary']['effects'] for r in results.values()], ignore_index=True)
    centers = pd.concat([r['centering'] for r in results.values()], ignore_index=True)
    cv_table = pd.concat([r['cv'] for r in results.values()], ignore_index=True)
    artifacts.csv(primary, 'primary_results.csv')
    artifacts.csv(sensitivity, 'sensitivity_results.csv')
    workbook = artifacts.write('primary_results.xlsx', lambda p: write_workbook(p,
        {'Primary results':primary, 'Primary effects':effects, 'Sensitivity results':sensitivity,
         'Descriptives':descriptions, 'Exclusions':exclusions, 'Centering checks':centers, 'Form CV':cv_table}), 'workbook')
    versions = {}
    for package in ['numpy','pandas','scipy','statsmodels','matplotlib','joblib','XlsxWriter']:
        versions[package] = importlib.metadata.version(package)
    bundle = {'configuration':config, 'versions':versions, 'primary_results':primary,
              'sensitivity_results':sensitivity, 'fitted_models':{p:_numeric_result(r['primary']) for p,r in results.items()},
              'sensitivity_models':{p:{form:_numeric_result(fit) for form,fit in r['sensitivity'].items()} for p,r in results.items()},
              'covariance_results':{p:r['primary']['fit'].cov_params() for p,r in results.items()},
              'prediction_grids':{p:r['prediction_grid'] for p,r in results.items()},
              'model_inputs':{p:r['primary']['data'] for p,r in results.items()},
              'transform_reference':{p:r['primary']['info'] for p,r in results.items()},
              'bootstrap_results':{p:r['bootstrap'] for p,r in results.items()}}
    bundle_path = artifacts.write('fitted_models_and_predictions.joblib', lambda p: joblib.dump(bundle, p), 'fitted_models')
    methods = [
        '# Per-property SST–Pyr interaction analysis', '',
        'Each recording is retained separately. Pyr is the reference population. Correlation is Fisher-transformed.',
        f'Model: `{FORMULA}`. Inference: {COVARIANCE_LABEL}, finite-cluster correction, t reference with G−1 degrees of freedom. This is not CR2.',
        'Primary Holm family: '+', '.join(properties)+'. Only primary interaction CR1-style p-values enter this family; sensitivity and bootstrap p-values are separate.',
        'Wild-cluster bootstrap: wildboottest WCR11, null imposed, Webb six-point weights, at least 9,999 draws; fixed per-property seeds. Unavailable bootstrap results are explicitly flagged.',
        'The bootstrap p-value is not substituted for the cluster-robust p-value and the reported CIs are not bootstrap CIs.',
        'Official bootstrap API: https://py-econometrics.github.io/wildboottest/library_apis/',
        'Package source: https://github.com/py-econometrics/wildboottest',
        'Overlap, leverage, and cluster-imbalance warnings are descriptive diagnostics; no rows are deleted on these grounds.',
        'Files and SHA-256 hashes are listed in manifest.csv and manifest.json.', '',
    ]
    for result in results.values():
        methods.extend(['## '+result['property'], transformation_summary(result), ''])
    artifacts.text('\n'.join(methods), 'methods_and_results.md')
    artifacts.text(json.dumps(versions, indent=2), 'package_versions.json')
    artifacts.write('analysis_code_snapshot.py', lambda p: p.write_text(Path(__file__).read_text(encoding='utf-8'), encoding='utf-8'), 'code')
    manifest = artifacts.manifest()
    print(f'Saved primary results, Excel workbook, {5*len(properties)} PNG/PDF figure pairs, and fitted models to {artifacts.root}', flush=True)
    return {'primary_results':primary, 'sensitivity_results':sensitivity, 'properties':results,
            'manifest':manifest, 'workbook':str(workbook), 'model_bundle':str(bundle_path), 'output_dir':str(artifacts.root)}


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--wild-worker':
        _wild_worker(sys.argv[2], sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='CSV with correlation_r, mouse_id, cell_type, and FR properties')
    parser.add_argument('--output', required=True)
    parser.add_argument('--bootstrap-python', default=None)
    parser.add_argument('--draws', type=int, default=9999)
    parser.add_argument('--seed', type=int, default=20260909)
    parser.add_argument('--no-cv', action='store_true')
    args = parser.parse_args()
    run_property_analysis(pd.read_csv(args.input), args.output, bootstrap_python=args.bootstrap_python,
                          bootstrap_draws=args.draws, seed=args.seed, cv=not args.no_cv)


if __name__ == '__main__':
    main()
