"""Focused checks for exclusions, centering, clustered inference and held-out mice."""
import unittest
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import sst_pyr_property_interactions as analysis


def example_data():
    rng = np.random.default_rng(23)
    x = rng.uniform(.2, 5., 48)
    cell_type = np.repeat(['Pyr', 'SST'], 24)
    z = .2 + .1*x + (cell_type == 'SST')*(-.1+.08*x) + rng.normal(0, .1, 48)
    return analysis.prepare_outcome(pd.DataFrame({
        'correlation_r': np.tanh(z), 'mouse_id': np.repeat([f'cage/{i}' for i in range(8)], 6),
        'cell_type': cell_type, 'mean_fr': x, 'recording_id': np.arange(48).astype(str),
    }))


class PropertyInteractionTests(unittest.TestCase):
    def test_exclusion_audit_includes_every_invalid_row(self):
        d = example_data()
        d.loc[0, 'correlation_r'] = 1.
        d.loc[1, 'correlation_r'] = -1.01
        d.loc[2, 'mouse_id'] = None
        d.loc[3, 'mean_fr'] = np.nan
        d.loc[4, 'cell_type'] = 'unknown'
        d = analysis.prepare_outcome(d)
        kept, audit = analysis.clean_property(d, 'mean_fr')
        self.assertEqual(len(kept), 43)
        self.assertEqual(set(audit['_input_row']), set(range(5)))
        self.assertIn('boundary_correlation', audit.iloc[0].exclusion_reasons)
        self.assertIn('outside', audit.iloc[1].exclusion_reasons)

    def test_centering_invariance_and_cluster_t(self):
        d, _ = analysis.clean_property(example_data(), 'mean_fr')
        for form in ['raw', 'log1p']:
            raw = analysis.fit_interaction(d, 'mean_fr', form, 'none')
            for center in ['mean', 'median']:
                fit = analysis.fit_interaction(d, 'mean_fr', form, center)
                a = raw['effects'].set_index('role').loc['interaction']
                b = fit['effects'].set_index('role').loc['interaction']
                np.testing.assert_allclose(raw['fit'].fittedvalues, fit['fit'].fittedvalues, atol=1e-10)
                self.assertAlmostEqual(a.estimate, b.estimate, places=10)
                self.assertAlmostEqual(a.p_raw, b.p_raw, places=10)
                self.assertAlmostEqual(b.p_raw, 2*stats.t.sf(abs(b.t_statistic), 7), places=10)
                expected = np.log1p(d.mean_fr).mean() if form == 'log1p' and center == 'mean' else None
                if expected is not None:
                    self.assertAlmostEqual(fit['info']['reference_original_units'], np.expm1(expected))

    def test_negative_property_disables_log(self):
        d = example_data()
        d.loc[0, 'mean_fr'] = -.1
        candidates, forms = analysis.candidate_variables(d, 'mean_fr')
        self.assertEqual(forms, ['raw'])
        self.assertNotIn('x_log1p', candidates)

    def test_no_shared_range_does_not_draw_predictions(self):
        d, _ = analysis.clean_property(example_data(), 'mean_fr')
        d.loc[d.cell_type == 'SST', 'mean_fr'] += 10
        _, context = analysis.describe_property(d, 'mean_fr')
        fit = analysis.fit_interaction(d, 'mean_fr', 'raw', 'mean')
        self.assertTrue(context['inadequate_overlap'])
        self.assertTrue(analysis.prediction_grid(fit, context).empty)

    def test_cv_uses_training_mouse_center(self):
        d, _ = analysis.clean_property(example_data(), 'mean_fr')
        pred, summary, errors = analysis.form_cross_validation(d, 'mean_fr', ['raw', 'log1p'], 'mean')
        self.assertTrue(errors.empty)
        self.assertEqual(len(pred), 2*len(d))
        self.assertTrue(summary.all_folds_completed.all())
        for _, row in pred.iterrows():
            train = d.loc[d.mouse_id != row.held_out_mouse, 'mean_fr']
            expected = train.mean() if row['transform'] == 'raw' else np.log1p(train).mean()
            self.assertAlmostEqual(row.training_center, expected)
            source_mouse = d.loc[d.recording_id == row.recording_id, 'mouse_id'].iloc[0]
            self.assertEqual(row.held_out_mouse, source_mouse)

    def test_unavailable_bootstrap_is_explicit_not_cr1(self):
        d, _ = analysis.clean_property(example_data(), 'mean_fr')
        fit = analysis.fit_interaction(d, 'mean_fr', 'raw', 'mean')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = analysis.wild_cluster_p(fit, python='nonexistent_python_for_test')
        self.assertEqual(result['status'], 'unavailable')
        self.assertTrue(np.isnan(result['p']))
        self.assertTrue(any('unavailable' in str(w.message) for w in caught))


if __name__ == '__main__':
    unittest.main()
