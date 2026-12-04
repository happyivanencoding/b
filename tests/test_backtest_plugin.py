import hashlib
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import func
from BacktestEngine import PtfBuilder, build_rolling_periods
from factor_config import (
    FACTOR_FAMILIES,
    factor_columns,
    make_signal_config,
    make_signal_dimensions,
    signal_options,
)


def _screen_minimal():
    rows = []
    dates = pd.to_datetime(['2024-01-31', '2024-02-29', '2024-03-31'])
    for security_index, isin in enumerate(['A', 'B', 'C']):
        for date_index, date in enumerate(dates):
            rows.append({
                'ISIN': isin,
                'Date': date,
                'Company SEDOL': isin,
                ' Benchmark ICB Supersector ': 'Industrials',
                'Exchange Country Region': 'Europe',
                'Weight in STOXX EUROPE 600': 1.0,
                'Benchmark Market Value Millions in EUR ': 100.0,
                'Revenue 5Y CAGR': security_index + date_index + 1.0,
                'Net Debt to Ebit': 5.0 - security_index + date_index,
            })
    return pd.DataFrame(rows)


def _fake_backtest(screen, returns, metric, list_noire_path, metadata=None, **options):
    components = (metadata or {}).get('components', [])
    return {
        'metadata': {**(metadata or {}), 'metric': metric},
        'composition': pd.DataFrame(components),
        'raw_variables': list(dict.fromkeys(
            component['raw_variable'] for component in components
        )),
        'raw_variable_weights': func.summarize_component_weights(components),
        'figure': None,
        'robust_score': 0.0,
        'top_bench_ratio': 0.0,
        'top_worst_ratio': 0.0,
    }


def _deterministic_backtest_data():
    """Construit un petit marché stable destiné aux tests d'équivalence."""
    benchmark = 'STOXX EUROPE 600'
    dates = pd.date_range('2023-12-31', periods=8, freq='ME')
    rows = []
    sedols = []
    for sector in range(1, 20):
        for company in range(4):
            isin = f'ISIN{sector:02d}{company}'
            sedol = f'S{sector:02d}{company:02d}-R'
            sedols.append(sedol)
            for date_index, date in enumerate(dates):
                rows.append({
                    'Date': date,
                    'ISIN': isin,
                    'Company SEDOL': sedol,
                    ' Benchmark ICB Supersector ': float(sector),
                    f'Weight in {benchmark}': 1 / 76,
                    'Benchmark Market Value Millions in EUR ': float(
                        100 + sector * 10 + company
                    ),
                    'Signal': float(company * 10 + sector + date_index / 10),
                })
    screen = pd.DataFrame(rows)
    return_dates = pd.bdate_range('2024-01-01', '2024-09-10')
    observations = np.arange(len(return_dates))
    returns = pd.DataFrame({
        sedol: (
            ((index % 7) - 3) * 0.00005
            + np.sin(observations + index) * 0.0001
        )
        for index, sedol in enumerate(sedols)
    }, index=return_dates)
    return screen, returns, benchmark


def _frame_digest(frame):
    """Calcule une empreinte stricte et reproductible d'un tableau de résultat."""
    content = frame.to_csv(
        index=True, float_format='%.17g', date_format='%Y-%m-%dT%H:%M:%S',
    ).encode()
    return hashlib.sha256(content).hexdigest()


def _assert_batches_exactly_equal(test_case, sequential, parallel):
    """Compare les sorties financières de deux lots dans leur ordre d'origine."""
    test_case.assertEqual(
        list(sequential['results']), list(parallel['results']),
    )
    frame_names = (
        'performance', 'top_holdings', 'worst_holdings',
        'ratios', 'period_metrics', 'composition',
    )
    scalar_names = (
        'robust_score', 'top_bench_ratio', 'top_worst_ratio',
        'active_max_drawdown', 'tracking_error_annualized',
        'min_rolling_3y_cagr',
    )
    for result_name in sequential['results']:
        expected = sequential['results'][result_name]
        actual = parallel['results'][result_name]
        for frame_name in frame_names:
            pd.testing.assert_frame_equal(
                expected[frame_name], actual[frame_name], check_exact=True,
            )
        pd.testing.assert_frame_equal(
            pd.DataFrame(expected['classic_metrics']),
            pd.DataFrame(actual['classic_metrics']),
            check_exact=True,
        )
        for scalar_name in scalar_names:
            np.testing.assert_equal(
                expected[scalar_name], actual[scalar_name],
            )


class TestChargementDonnees(unittest.TestCase):
    """Vérifie la projection des colonnes et la fenêtre historique chargée."""

    def test_filtre_de_variables_par_donnees_manquantes_dans_univers(self):
        screen = pd.DataFrame({
            'Date': pd.to_datetime([
                '2024-01-31', '2024-01-31', '2024-02-29', '2024-02-29',
            ]),
            f'Weight in {func.DEFAULT_BENCHMARK}': [1.0, 0.0, 1.0, 0.0],
            'Signal fiable': [1.0, np.nan, 2.0, 3.0],
            'Signal incomplet': [np.nan, np.nan, 1.0, np.nan],
        })
        with patch.object(
            func,
            'factor_columns',
            return_value=['Signal fiable', 'Signal incomplet', 'Signal absent'],
        ):
            result = func.plot_variable_missingness(
                screen,
                families='growth',
                threshold=40,
                show_plot=False,
            )

        self.assertEqual(result['selected_variables'], ['Signal fiable'])
        self.assertEqual(
            result['excluded_variables'], ['Signal incomplet', 'Signal absent'],
        )
        summary = result['summary'].set_index('variable')
        self.assertEqual(summary.loc['Signal fiable', 'missing_pct'], 0.0)
        self.assertEqual(summary.loc['Signal incomplet', 'missing_pct'], 50.0)
        self.assertEqual(summary.loc['Signal absent', 'missing_pct'], 100.0)
        self.assertEqual(summary.loc['Signal absent', 'selection_reason'], 'colonne absente')
        self.assertEqual(result['threshold_pct'], 40.0)
        self.assertEqual(len(result['figure'].data), 3)

        fraction_result = func.assess_variable_missingness(
            screen,
            variables=['Signal fiable', 'Signal incomplet'],
            threshold=0.4,
        )
        self.assertEqual(fraction_result['selected_variables'], ['Signal fiable'])
        self.assertEqual(fraction_result['threshold_pct'], 40.0)

    def test_start_date_conserve_uniquement_le_lookback_demande(self):
        benchmark = 'STOXX EUROPE 600'
        screen = pd.DataFrame({
            'Date': pd.to_datetime([
                '2022-12-31', '2023-06-30', '2023-12-31', '2024-01-31',
            ]),
            'ISIN': ['A', 'A', 'A', 'A'],
            'Company SEDOL': ['AAA-R'] * 4,
            ' Benchmark ICB Supersector ': [1.0] * 4,
            'Exchange Country Region': ['Europe'] * 4,
            f'Weight in {benchmark}': [1.0] * 4,
            'Benchmark Market Value Millions in EUR ': [100.0] * 4,
            'Signal': [1.0, 2.0, 3.0, 4.0],
            'Colonne inutile': [9.0] * 4,
        })
        returns = pd.DataFrame(
            {'AAA-R': [0.01, 0.02, 0.03], 'HORS-BENCH': [0.0, 0.0, 0.0]},
            index=pd.to_datetime(['2023-12-29', '2024-01-02', '2024-01-03']),
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            screen_path = directory / 'screen.parquet'
            returns_path = directory / 'returns.parquet'
            screen.to_parquet(screen_path, index=False)
            returns.to_parquet(returns_path)
            loaded_screen, loaded_returns = func.load_backtest_data(
                screen_path,
                returns_path,
                variables=['Signal'],
                bench=benchmark,
                start_date='2024-01-01',
                lookback_periods=6,
            )

        self.assertEqual(loaded_screen['Date'].min(), pd.Timestamp('2023-12-31'))
        self.assertNotIn('Colonne inutile', loaded_screen.columns)
        self.assertEqual(list(loaded_returns.columns), ['AAA-R'])
        self.assertEqual(loaded_returns.index.min(), pd.Timestamp('2024-01-02'))
        self.assertIsInstance(
            loaded_screen['Company SEDOL'].dtype, pd.CategoricalDtype,
        )
        self.assertIsInstance(
            loaded_screen['Exchange Country Region'].dtype,
            pd.CategoricalDtype,
        )
        self.assertEqual(str(loaded_screen[' Benchmark ICB Supersector '].dtype), 'Int8')

    def test_lookback_negatif_est_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            screen_path = Path(directory) / 'screen.parquet'
            returns_path = Path(directory) / 'returns.parquet'
            pd.DataFrame({'Date': pd.to_datetime(['2024-01-31'])}).to_parquet(
                screen_path, index=False,
            )
            pd.DataFrame(index=pd.to_datetime(['2024-01-31'])).to_parquet(
                returns_path,
            )
            with self.assertRaises(ValueError):
                func.load_backtest_data(
                    screen_path, returns_path, start_date='2024-01-01',
                    lookback_periods=-1,
                )


class TestConfigurationSignaux(unittest.TestCase):
    """Vérifie les règles de direction et les configurations réellement utilisées."""

    def test_catalogue_restreint_aux_sept_familles_canoniques(self):
        self.assertEqual(tuple(FACTOR_FAMILIES), (
            'growth', 'quality', 'value', 'momentum', 'lowvol', 'dividend', 'size',
        ))
        growth_variables = factor_columns('growth')
        self.assertEqual(growth_variables, FACTOR_FAMILIES['growth'])
        self.assertIn('Revenue 5Y CAGR', growth_variables)
        self.assertNotIn('Net Debt to Ebit', growth_variables)
        self.assertIn('Net Debt to Ebit', factor_columns('quality'))

        all_variables = [
            variable
            for family_variables in FACTOR_FAMILIES.values()
            for variable in family_variables
        ]
        self.assertEqual(len(all_variables), len(set(all_variables)))

    def test_liste_unitaire_detecte_automatiquement_la_direction(self):
        screen = _screen_minimal()
        with patch.object(func, 'run_top_worst_backtest', side_effect=_fake_backtest):
            batch = func.test_unitary_signals(
                screen, pd.DataFrame(), ['Net Debt to Ebit'], None,
                dimensions=('level',),
            )

        component = batch['results']['Net Debt to Ebit | level']['metadata'][
            'components'
        ][0]
        self.assertFalse(component['higher_is_better'])
        self.assertEqual(set(batch), {'screen', 'results'})

    def test_unitaire_sans_dimensions_utilise_uniquement_une_periode(self):
        screen = _screen_minimal()
        with patch.object(func, 'run_top_worst_backtest', side_effect=_fake_backtest):
            batch = func.test_unitary_signals(
                screen, pd.DataFrame(), ['Revenue 5Y CAGR'], None,
            )

        self.assertEqual(list(batch['results']), [
            'Revenue 5Y CAGR | level',
            'Revenue 5Y CAGR | pct_1',
            'Revenue 5Y CAGR | diff_1',
            'Revenue 5Y CAGR | rank_diff_1',
        ])
        self.assertFalse(any(
            str(column).startswith('Unitary_')
            for column in batch['screen'].columns
        ))
        self.assertIn('Revenue 5Y CAGR__pct_1', batch['screen'].columns)
        self.assertIn('Revenue 5Y CAGR__diff_1', batch['screen'].columns)
        self.assertIn('Revenue 5Y CAGR__rank_diff_1', batch['screen'].columns)

    def test_plusieurs_horizons_partagent_un_seul_tri(self):
        screen = _screen_minimal()
        options = signal_options(pct_1=1.0, diff_3=1.0, rank_diff_1=1.0)
        original_sort_values = pd.DataFrame.sort_values
        with patch.object(
            pd.DataFrame,
            'sort_values',
            autospec=True,
            side_effect=original_sort_values,
        ) as sort_values:
            result = func.calculate_composite_score(
                screen, 'Score', {'Revenue 5Y CAGR': options},
            )

        self.assertEqual(sort_values.call_count, 1)
        for dimension in ('pct_1', 'diff_3', 'rank_diff_1'):
            self.assertIn(f'Revenue 5Y CAGR__{dimension}', result.columns)

    def test_generation_de_toutes_les_dimensions_unitaires(self):
        dimensions = make_signal_dimensions(periods=(1, 3, 6, 12))

        self.assertEqual(dimensions, (
            'level',
            'pct_1', 'pct_3', 'pct_6', 'pct_12',
            'diff_1', 'diff_3', 'diff_6', 'diff_12',
            'rank_diff_1', 'rank_diff_3', 'rank_diff_6', 'rank_diff_12',
        ))

        screen = _screen_minimal()
        with patch.object(func, 'run_top_worst_backtest', side_effect=_fake_backtest):
            batch = func.test_unitary_signals(
                screen, pd.DataFrame(), ['Revenue 5Y CAGR'], None,
                dimensions=dimensions,
            )
        self.assertEqual(len(batch['results']), 13)

    def test_anciens_poids_designent_une_periode(self):
        options = signal_options(pct=0.3, diff=0.4, rank_diff=0.5)

        self.assertEqual(options['weight_pct_1'], 0.3)
        self.assertEqual(options['weight_diff_1'], 0.4)
        self.assertEqual(options['weight_rank_diff_1'], 0.5)
        self.assertNotIn('weight_pct', options)

    def test_composition_exclut_les_variables_absentes(self):
        screen = _screen_minimal()
        config = {
            'Revenue 5Y CAGR': signal_options(level=1.0),
            'Variable absente': signal_options(level=1.0),
        }
        with patch.object(func, 'run_top_worst_backtest', side_effect=_fake_backtest):
            batch = func.test_composite_signals(
                screen, pd.DataFrame(), {'Mixte': config}, None,
            )

        result = batch['results']['Mixte']
        self.assertEqual(result['raw_variables'], ['Revenue 5Y CAGR'])
        self.assertNotIn('Variable absente', result['composition']['raw_variable'].tolist())

    def test_rank_diff_mesure_l_amelioration_du_rang_oriente(self):
        dates = pd.to_datetime(['2024-01-31', '2024-02-29'])
        values = {
            'A': ((1.0, 3.0), 'Industrials'),
            'B': ((2.0, 2.0), 'Industrials'),
            'C': ((3.0, 1.0), 'Industrials'),
            'D': ((1000.0, 0.0), 'Banks'),
        }
        rows = []
        for isin, (observations, industry) in values.items():
            for date, value in zip(dates, observations):
                rows.append({
                    'ISIN': isin,
                    'Date': date,
                    ' Benchmark ICB Supersector ': industry,
                    'Exchange Country Region': 'Europe',
                    'Net Debt to Ebit': value,
                })
        screen = pd.DataFrame(rows)
        config = {
            'Net Debt to Ebit': signal_options(
                higher_is_better=False, rank_diff=1.0,
            ),
        }

        scored = func.calculate_composite_score(screen, 'Score_Rank', config)
        latest = scored.loc[scored['Date'].eq(dates[-1])].set_index('ISIN')
        composition = func.describe_signal_config(config)

        self.assertLess(latest.loc['A', 'Net Debt to Ebit__rank_diff_1'], 0)
        self.assertGreater(latest.loc['C', 'Net Debt to Ebit__rank_diff_1'], 0)
        self.assertEqual(latest.loc['D', 'Net Debt to Ebit__rank_diff_1'], 0)
        self.assertLess(latest.loc['A', 'Score_Rank'], latest.loc['C', 'Score_Rank'])
        self.assertTrue(composition[0]['higher_is_better'])
        self.assertFalse(composition[0]['source_higher_is_better'])
        generated = make_signal_config(
            variables=['Net Debt to Ebit'], transformations=('rank_diff',),
        )
        self.assertEqual(generated['Net Debt to Ebit']['weight_rank_diff_1'], 1.0)

    def test_comparaisons_explicitent_trois_six_et_douze_periodes(self):
        dates = pd.date_range('2023-01-31', periods=13, freq='ME')
        rows = []
        for isin, observations in {
            'A': range(1, 14),
            'B': range(13, 0, -1),
        }.items():
            for date, value in zip(dates, observations):
                rows.append({
                    'ISIN': isin,
                    'Date': date,
                    ' Benchmark ICB Supersector ': 'Industrials',
                    'Exchange Country Region': 'Europe',
                    'Signal': float(value),
                })
        screen = pd.DataFrame(rows)
        config = {
            'Signal': signal_options(
                pct_3=1.0, pct_6=1.0, pct_12=1.0,
                diff_3=1.0, diff_6=1.0, diff_12=1.0,
                rank_diff_3=1.0, rank_diff_6=1.0, rank_diff_12=1.0,
            ),
        }

        scored = func.calculate_composite_score(screen, 'Score_Multi', config)
        latest = scored.loc[
            scored['Date'].eq(dates[-1]) & scored['ISIN'].eq('A')
        ].iloc[0]

        self.assertAlmostEqual(latest['Signal__diff_3'], 3.0)
        self.assertAlmostEqual(latest['Signal__diff_6'], 6.0)
        self.assertAlmostEqual(latest['Signal__diff_12'], 12.0)
        self.assertAlmostEqual(latest['Signal__pct_3'], 13 / 10 - 1)
        self.assertAlmostEqual(latest['Signal__pct_6'], 13 / 7 - 1)
        self.assertAlmostEqual(latest['Signal__pct_12'], 13 / 1 - 1)
        self.assertGreater(latest['Signal__rank_diff_12'], 0)


class TestLotsStandardises(unittest.TestCase):
    """Vérifie la structure commune et le parcours destiné aux exports."""

    def test_les_trois_tests_retournent_screen_et_results(self):
        screen = _screen_minimal()
        with patch.object(func, 'run_top_worst_backtest', side_effect=_fake_backtest):
            unitary = func.test_unitary_signals(
                screen, pd.DataFrame(), ['Revenue 5Y CAGR'], None,
                dimensions=('level',),
            )
            incremental = func.test_incremental_signals(
                unitary['screen'], pd.DataFrame(),
                {'Revenue 5Y CAGR': signal_options(level=1.0)},
                {'Net Debt to Ebit': signal_options(
                    higher_is_better=False, level=1.0,
                )},
                None,
            )
            composite = func.test_composite_signals(
                incremental['screen'], pd.DataFrame(),
                {'Mixte': {'Revenue 5Y CAGR': signal_options(level=1.0)}},
                None,
            )

        for batch in (unitary, incremental, composite):
            self.assertEqual(set(batch), {'screen', 'results'})

        paths = [
            path for path, _ in func._iter_backtest_results({
                'unitary': unitary,
                'incremental': incremental,
                'composite': composite,
            })
        ]
        self.assertEqual(paths, [
            'unitary / Revenue 5Y CAGR | level',
            'incremental / Baseline',
            'incremental / Net Debt to Ebit',
            'composite / Mixte',
        ])

    def test_incremental_prepare_les_scores_avant_le_backtest(self):
        screen = _screen_minimal()
        original_columns = list(screen.columns)
        captured = {}

        def fake_backtest_with_metric(
                task_screen, returns, metric, list_noire_path,
                metadata=None, **options):
            self.assertIn(metric, task_screen.columns)
            return _fake_backtest(
                task_screen, returns, metric, list_noire_path,
                metadata=metadata, **options,
            )

        real_run_signal_tasks = func._run_signal_tasks

        def inspect_tasks(task_screen, returns, tasks, list_noire_path,
                          backtest_options, n_jobs):
            captured['screen_columns'] = list(task_screen.columns)
            captured['tasks'] = tasks
            return real_run_signal_tasks(
                task_screen, returns, tasks, list_noire_path,
                backtest_options, n_jobs,
            )

        with patch.object(
                func, 'run_top_worst_backtest',
                side_effect=fake_backtest_with_metric), patch.object(
                    func, '_run_signal_tasks',
                    side_effect=inspect_tasks):
            batch = func.test_incremental_signals(
                screen,
                pd.DataFrame(),
                {'Revenue 5Y CAGR': signal_options(level=1.0)},
                {'Net Debt to Ebit': signal_options(
                    higher_is_better=False, diff_1=1.0,
                )},
                None,
                n_jobs=1,
            )

        self.assertNotIn('Revenue 5Y CAGR', captured['screen_columns'])
        self.assertNotIn('Net Debt to Ebit', captured['screen_columns'])
        self.assertTrue(all(
            'metric_values' in task
            and 'score_specification' not in task
            for task in captured['tasks']
        ))
        self.assertEqual(list(batch['screen'].columns), original_columns)
        self.assertFalse(any(
            str(column).startswith('Score_')
            or str(column).endswith('__diff_1')
            for column in batch['screen'].columns
        ))


class TestBenchmarkExplicite(unittest.TestCase):
    """Vérifie l'injection directe de la performance du benchmark."""

    def test_ptf_builder_copie_le_benchmark_fourni(self):
        benchmark = pd.Series(
            [1.0, 1.1], index=pd.to_datetime(['2024-01-01', '2024-01-02']),
        )
        builder = PtfBuilder(
            screen=pd.DataFrame(), returns=pd.DataFrame(), bench='Benchmark',
            percentile=0.13, metrics='Score', liste_noire=None,
            bench_perf=benchmark,
        )
        self.assertTrue(builder.perf_bench.equals(benchmark))
        self.assertIsNot(builder.perf_bench, benchmark)

    def test_un_benchmark_fourni_n_est_pas_recalcule(self):
        dates = pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03'])
        benchmark = pd.Series([1.0, 1.01, 1.02], index=dates)
        top = PtfBuilder.__new__(PtfBuilder)
        worst = PtfBuilder.__new__(PtfBuilder)
        top.perf_ptf = pd.Series([1.0, 1.02, 1.04], index=dates)
        worst.perf_ptf = pd.Series([1.0, 0.99, 0.98], index=dates)
        top.perf_bench = benchmark
        worst.perf_bench = benchmark.copy()
        top.sec_list_historical = pd.DataFrame()
        worst.sec_list_historical = pd.DataFrame()
        top.backtest_get_bench_perf = Mock()
        top._calculate_robust_score = lambda *args: (0.0, 0.0, 0.0)
        top._calculate_classic_metrics = lambda *args, **kwargs: {}
        top._calculate_period_metrics = lambda *args, **kwargs: pd.DataFrame()

        result = PtfBuilder.calculate_top_vs_bottom_results(
            top, worst, period_breakpoints=[],
        )

        top.backtest_get_bench_perf.assert_not_called()
        self.assertTrue(result['performance']['Bench'].equals(benchmark))

    def test_run_options_sont_transmises_aux_builders(self):
        benchmark = pd.Series([1.0], index=pd.to_datetime(['2024-01-01']))
        top = Mock()
        worst = Mock()
        top.sec_list_historical = pd.DataFrame()
        worst.sec_list_historical = pd.DataFrame()
        top.calculate_top_vs_bottom_results.return_value = {
            'robust_score': 0.0,
            'top_bench_ratio': 0.0,
            'top_worst_ratio': 0.0,
            'performance': pd.DataFrame(),
            'ratios': pd.DataFrame(),
            'classic_metrics': {},
            'period_metrics': pd.DataFrame(),
        }
        with (
            patch.object(func, '_backtest_inputs', return_value=(
                pd.DataFrame(), pd.DataFrame(),
            )),
            patch.object(
                func, 'PtfBuilder', side_effect=[top, worst, top, worst],
            ) as constructor,
        ):
            result = func.run_top_worst_backtest(
                pd.DataFrame(), pd.DataFrame(), 'Score', None,
                bench='Benchmark', bench_perf=benchmark,
                start_date='2021-02-03', freq_rebal=3,
                fill_method='drift', period_breakpoints=[],
                show_plot=False, build_figure=False,
            )
            retained_result = func.run_top_worst_backtest(
                pd.DataFrame(), pd.DataFrame(), 'Score', None,
                bench='Benchmark', bench_perf=benchmark,
                start_date='2021-02-03', freq_rebal=3,
                fill_method='drift', period_breakpoints=[],
                show_plot=False, build_figure=False,
                retain_builders=True,
            )

        for call in constructor.call_args_list:
            self.assertIs(call.kwargs['bench_perf'], benchmark)
        for builder in (top, worst):
            self.assertEqual(builder.start_date, pd.Timestamp('2021-02-03'))
            self.assertEqual(builder.freq_rebal, 3)
            self.assertEqual(builder.fill_method, 'drift')
        self.assertTrue(result['metadata']['benchmark_performance_provided'])
        self.assertFalse(result['metadata']['builders_retained'])
        self.assertNotIn('top_builder', result)
        self.assertNotIn('worst_builder', result)
        self.assertTrue(retained_result['metadata']['builders_retained'])
        self.assertIs(retained_result['top_builder'], top)
        self.assertIs(retained_result['worst_builder'], worst)


class TestOptimisationsMemoire(unittest.TestCase):
    """Vérifie le partage des entrées et de la préparation mensuelle."""

    def test_builders_partagent_les_entrees_en_lecture_seule(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        builder = PtfBuilder(
            screen=screen, returns=returns, bench=benchmark,
            percentile=0.13, metrics='Signal', liste_noire=None,
        )

        self.assertIs(builder.screen, screen)
        self.assertIs(builder.returns, returns)

    def test_projection_ne_modifie_pas_le_screen_source(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        target = 'Benchmark Market Value Millions in EUR '
        source = target.rstrip()
        screen.rename(columns={target: source}, inplace=True)

        projected_screen, _ = func._backtest_inputs(
            screen, returns, metric='Signal', bench=benchmark,
        )

        self.assertNotIn(target, screen.columns)
        self.assertIn(target, projected_screen.columns)

    def test_secteur_manquant_conserve_le_rang_global_historique(self):
        builder = PtfBuilder.__new__(PtfBuilder)
        builder.score_neutral = 'ICB 19'
        frame = pd.DataFrame({
            'Score': [1.0, 2.0, 3.0],
            ' Benchmark ICB Supersector ': [1.0, 1.0, np.nan],
        })

        result = builder.neutralise_score_by_secteur(frame, ['Score'])

        self.assertEqual(result['Score'].tolist(), [0.0, 1.0, 1.0])

    def test_worst_reutilise_la_preparation_mensuelle_du_top(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        top = PtfBuilder(
            screen=screen, returns=returns, bench=benchmark,
            percentile=0.13, metrics='Signal', liste_noire=None, Top=True,
            esg_exclusion=0,
        )
        worst = PtfBuilder(
            screen=screen, returns=returns, bench=benchmark,
            percentile=0.13, metrics='Signal', liste_noire=None, Top=False,
            esg_exclusion=0,
        )

        with (
            warnings.catch_warnings(),
            patch('tqdm.tqdm', side_effect=lambda values, **kwargs: values),
            patch.object(worst, 'sec_list_spot', wraps=worst.sec_list_spot) as call,
        ):
            warnings.simplefilter('ignore')
            top.generic_histo_seclists_pair(
                worst, start_date=pd.Timestamp('2024-01-01'),
                freq_rebal=1, fill_method='copy',
            )

        call.assert_not_called()
        self.assertFalse(top.sec_list_historical.empty)
        self.assertFalse(worst.sec_list_historical.empty)

    def test_mois_sans_poids_prolonge_les_positions_par_derive(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        weight_column = f'Weight in {benchmark}'
        missing_date = pd.Timestamp('2024-02-29')
        screen.loc[screen['Date'].eq(missing_date), weight_column] = np.nan
        top = PtfBuilder(
            screen=screen, returns=returns, bench=benchmark,
            percentile=0.13, metrics='Signal', liste_noire=None, Top=True,
            esg_exclusion=0,
        )
        worst = PtfBuilder(
            screen=screen, returns=returns, bench=benchmark,
            percentile=0.13, metrics='Signal', liste_noire=None, Top=False,
            esg_exclusion=0,
        )

        with (
            warnings.catch_warnings(record=True) as captured,
            patch('tqdm.tqdm', new=lambda values, **kwargs: values),
        ):
            warnings.simplefilter('always')
            top.generic_histo_seclists_pair(
                worst, start_date=pd.Timestamp('2024-01-01'),
                freq_rebal=1, fill_method='drift',
            )

        warning_messages = [str(item.message) for item in captured]
        self.assertTrue(any(
            '2024-02-29' in message
            and 'positions précédentes sont prolongées par dérive' in message
            for message in warning_messages
        ))
        previous_date = pd.Timestamp('2024-02-01')
        carried_date = pd.Timestamp('2024-03-01')
        for builder in (top, worst):
            previous = builder.sec_list_historical.loc[
                builder.sec_list_historical['Date'].eq(previous_date)
            ]
            carried = builder.sec_list_historical.loc[
                builder.sec_list_historical['Date'].eq(carried_date)
            ]
            self.assertFalse(previous.empty)
            self.assertFalse(carried.empty)
            self.assertSetEqual(set(previous['ISIN']), set(carried['ISIN']))
            self.assertAlmostEqual(carried['Weight'].sum(), 1.0, places=12)

    def test_deux_signaux_reutilisent_la_meme_base_mensuelle(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        screen['Signal 2'] = screen['Signal']
        cache = {}
        original_polyfit = np.polyfit
        with (
            warnings.catch_warnings(),
            patch('tqdm.tqdm', new=lambda values, **kwargs: values),
            patch(
                'BacktestEngine.np.polyfit', side_effect=original_polyfit,
            ) as polyfit,
        ):
            warnings.simplefilter('ignore')
            benchmark_performance = func.calculate_benchmark_performance(
                screen, returns, bench=benchmark, start_date='2024-01-01',
            )
            first = func.run_top_worst_backtest(
                screen, returns, 'Signal', None,
                bench=benchmark, bench_perf=benchmark_performance,
                start_date='2024-01-01', period_breakpoints=[],
                show_plot=False, build_figure=False,
                monthly_base_cache=cache,
            )
            first_call_count = polyfit.call_count
            cached_frames = [
                value['df'] for key, value in cache.items()
                if key != '_source_id'
            ]
            second = func.run_top_worst_backtest(
                screen, returns, 'Signal 2', None,
                bench=benchmark, bench_perf=benchmark_performance,
                start_date='2024-01-01', period_breakpoints=[],
                show_plot=False, build_figure=False,
                monthly_base_cache=cache,
            )

        self.assertGreater(first_call_count, 0)
        self.assertEqual(polyfit.call_count, first_call_count)
        self.assertTrue(cached_frames)
        self.assertTrue(all(
            'Company SEDOL' not in frame.columns for frame in cached_frames
        ))
        self.assertTrue(all(
            not isinstance(frame.index, pd.CategoricalIndex)
            for frame in cached_frames
        ))
        pd.testing.assert_frame_equal(
            first['performance'], second['performance'], check_exact=True,
        )


class TestParallelisationSignaux(unittest.TestCase):
    """Vérifie l'équivalence stricte des lots séquentiels et parallèles."""

    @staticmethod
    def _inputs():
        screen, returns, benchmark = _deterministic_backtest_data()
        screen['Exchange Country Region'] = 'Europe'
        screen['Signal 2'] = screen['Signal']
        screen['Signal 3'] = screen['Signal']
        benchmark_performance = func.calculate_benchmark_performance(
            screen, returns, bench=benchmark, start_date='2024-01-01',
        )
        options = {
            'bench': benchmark,
            'bench_perf': benchmark_performance,
            'start_date': '2024-01-01',
            'period_breakpoints': [],
            'show_plot': False,
            'build_figure': False,
        }
        return screen, returns, options

    def test_signaux_unitaires_paralleles_restent_exacts(self):
        screen, returns, options = self._inputs()
        config = {
            variable: signal_options(level=1.0)
            for variable in ('Signal', 'Signal 2', 'Signal 3')
        }
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sequential = func.test_unitary_signals(
                screen.copy(), returns, config, None,
                dimensions=('level',), n_jobs=1,
                monthly_base_cache={}, **options,
            )
            parallel = func.test_unitary_signals(
                screen.copy(), returns, config, None,
                dimensions=('level',), n_jobs=2,
                monthly_base_cache={}, **options,
            )

        _assert_batches_exactly_equal(self, sequential, parallel)
        self.assertFalse(any(
            str(column).startswith('Unitary_')
            for column in parallel['screen'].columns
        ))

    def test_composites_paralleles_restent_exacts_et_ordonnes(self):
        screen, returns, options = self._inputs()
        options = {**options, 'build_figure': True}
        composites = {
            name: {variable: signal_options(level=1.0)}
            for name, variable in (
                ('Composite A', 'Signal'),
                ('Composite B', 'Signal 2'),
                ('Composite C', 'Signal 3'),
            )
        }
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sequential = func.test_composite_signals(
                screen.copy(), returns, composites, None,
                n_jobs=1, monthly_base_cache={}, **options,
            )
            parallel = func.test_composite_signals(
                screen.copy(), returns, composites, None,
                n_jobs=2, monthly_base_cache={}, **options,
            )

        _assert_batches_exactly_equal(self, sequential, parallel)
        self.assertEqual(
            list(parallel['results']), list(composites),
        )
        self.assertTrue(all(
            result['figure'] is not None
            for result in parallel['results'].values()
        ))

    def test_candidats_incrementaux_paralleles_restent_exacts(self):
        screen, returns, options = self._inputs()
        baseline = {'Signal': signal_options(level=1.0)}
        candidates = {
            variable: signal_options(level=1.0)
            for variable in ('Signal 2', 'Signal 3')
        }
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sequential = func.test_incremental_signals(
                screen.copy(), returns, baseline, candidates, None,
                n_jobs=1, monthly_base_cache={}, **options,
            )
            parallel = func.test_incremental_signals(
                screen.copy(), returns, baseline, candidates, None,
                n_jobs=2, monthly_base_cache={}, **options,
            )

        _assert_batches_exactly_equal(self, sequential, parallel)
        self.assertEqual(
            list(parallel['results']), ['Baseline', 'Signal 2', 'Signal 3'],
        )

    def test_n_jobs_invalide_est_refuse(self):
        screen = _screen_minimal()
        with self.assertRaisesRegex(ValueError, 'n_jobs'):
            func.test_composite_signal(
                screen, pd.DataFrame(), 'Score',
                {'Revenue 5Y CAGR': signal_options(level=1.0)},
                None, n_jobs=0,
            )

    def test_options_lourdes_sont_refusees_en_parallele(self):
        config = {
            variable: signal_options(level=1.0)
            for variable in ('Revenue 5Y CAGR', 'Net Debt to Ebit')
        }
        for option, value in (
            ('retain_builders', True),
            ('save_path', Path('resultat_unique.html')),
        ):
            with self.subTest(option=option), self.assertRaisesRegex(
                ValueError, option,
            ):
                func.test_unitary_signals(
                    _screen_minimal(), pd.DataFrame(), config, None,
                    dimensions=('level',), n_jobs=2,
                    **{option: value},
                )


class TestExportCumulatif(unittest.TestCase):
    """Vérifie l'ajout et le remplacement des tests dans un export nommé."""

    @staticmethod
    def _resultat(test_type, test_name, raw_variables, score):
        dates = pd.to_datetime(['2024-01-01', '2024-01-02'])
        components = [
            {
                'role': test_type,
                'raw_variable': variable,
                'dimension': 'level',
                'weight': 1.0,
                'higher_is_better': True,
            }
            for variable in raw_variables
        ]
        return {
            'figure': None,
            'metadata': {
                'test_type': test_type,
                'test_name': test_name,
                'metric': test_name,
                'components': components,
            },
            'performance': pd.DataFrame({
                'Top': [100.0, 100.0 * (1 + score)],
                'Worst': [100.0, 99.0],
                'Bench': [100.0, 100.5],
            }, index=dates),
            'ratios': pd.DataFrame({'Top/Bench': [1.0, 1 + score]}, index=dates),
            'top_holdings': pd.DataFrame({
                'Date': dates, 'ISIN': ['A', 'A'], 'Weight': [1.0, 1.0],
            }),
            'worst_holdings': pd.DataFrame({
                'Date': dates, 'ISIN': ['B', 'B'], 'Weight': [1.0, 1.0],
            }),
            'raw_variables': raw_variables,
            'raw_variable_weights': func.summarize_component_weights(components),
            'classic_metrics': {'Top': {'total_return': score}},
            'period_metrics': pd.DataFrame([{
                'period_id': 'since_2024',
                'period_label': 'Depuis 2024',
                'active_cagr': score,
                'top_worst_cagr': score,
                'top_sharpe_ratio': score,
            }]),
            'robust_score': score,
            'top_bench_ratio': score,
            'top_worst_ratio': score,
            'observation_count': 2,
        }

    def test_meme_nom_ajoute_puis_remplace_par_test_path(self):
        unitary_path = 'unitary / Revenue | level'
        composite_path = 'composite / Composite A'
        with tempfile.TemporaryDirectory() as directory:
            unitary = {
                'unitary': {
                    'Revenue | level': self._resultat(
                        'unitary', 'Revenue | level', ['Revenue'], 0.1,
                    ),
                },
            }
            composite = {
                'composite': {
                    'Composite A': self._resultat(
                        'composite', 'Composite A', ['Revenue', 'FCF'], 0.2,
                    ),
                },
            }
            func.export_backtest_results(
                unitary, directory, export_name='recherche',
                export_html=False, export_png=False,
            )
            unitary_only_analysis = func.reconstruct_backtest_analysis(
                export_dir=Path(directory) / 'recherche',
            )
            func.export_backtest_results(
                composite, directory, export_name='recherche',
                export_html=False, export_png=False,
            )
            unitary['unitary']['Revenue | level'] = self._resultat(
                'unitary', 'Revenue | level', ['Revenue'], 0.9,
            )
            bundle = func.export_backtest_results(
                unitary, directory, export_name='recherche',
                export_html=False, export_png=False,
            )
            export_dir = Path(directory) / 'recherche'
            sources = func._load_saved_performances(export_dir)
            analysis = func.reconstruct_backtest_analysis(export_dir=export_dir)
            exported_metrics = pd.read_csv(export_dir / 'backtest_metrics.csv')
            legacy_files = [
                export_dir / filename
                for filename in (
                    'backtest_summary.csv', 'signal_composition.csv',
                    'classic_metrics.csv', 'period_metrics.csv',
                    'metrics_by_period.csv',
                )
            ]
            exported_ratio_files = list((export_dir / 'data').glob('*_ratios.csv'))
            holdings_directory_exists = (export_dir / 'holdings').exists()
            figures_directory_exists = (export_dir / 'figures').exists()

        self.assertEqual(
            unitary_only_analysis['summary']['test_path'].tolist(),
            [unitary_path],
        )
        self.assertSetEqual(
            set(bundle['summary']['test_path']),
            {unitary_path, composite_path},
        )
        self.assertEqual(bundle['summary']['test_path'].nunique(), 2)
        latest_score = bundle['summary'].set_index('test_path').loc[
            unitary_path, 'robust_score'
        ]
        self.assertAlmostEqual(latest_score, 0.9)
        self.assertEqual(
            bundle['composition'].groupby('test_path').size().to_dict(),
            {unitary_path: 1, composite_path: 2},
        )
        self.assertEqual(bundle['classic_metrics']['test_path'].nunique(), 2)
        self.assertEqual(bundle['period_metrics']['test_path'].nunique(), 2)
        self.assertEqual(bundle['metrics_by_period']['test_path'].nunique(), 2)
        self.assertEqual(len(bundle['registry']), 2)
        self.assertSetEqual(set(sources), {unitary_path, composite_path})
        self.assertAlmostEqual(
            sources[unitary_path]['performance']['Top'].iloc[-1], 190.0,
        )
        self.assertEqual(analysis['summary']['test_path'].nunique(), 2)
        self.assertEqual(analysis['metrics_by_period']['test_path'].nunique(), 2)
        self.assertSetEqual(
            set(exported_metrics['test_path']), {unitary_path, composite_path},
        )
        self.assertSetEqual(
            set(exported_metrics['scope']), {'total', 'subperiod'},
        )
        self.assertIn('composition_recipe', exported_metrics.columns)
        self.assertIn('components_json', exported_metrics.columns)
        self.assertTrue(exported_metrics.loc[
            exported_metrics['test_path'] == composite_path,
            'components_json',
        ].notna().all())
        composite_components = json.loads(exported_metrics.loc[
            (exported_metrics['test_path'] == composite_path)
            & (exported_metrics['scope'] == 'total'),
            'components_json',
        ].iloc[0])
        self.assertEqual(len(composite_components), 2)
        self.assertFalse(any(path.exists() for path in legacy_files))
        self.assertFalse(exported_ratio_files)
        self.assertFalse(holdings_directory_exists)
        self.assertFalse(figures_directory_exists)

    def test_nom_incremental_long_reste_exportable(self):
        """Vérifie qu'un chemin incrémental long ne dépasse pas la limite Windows."""
        test_path = 'incremental / by_family / momentum / rank_diff_12'
        results = {
            'incremental': {
                'by_family': {
                    'momentum': {
                        'rank_diff_12': self._resultat(
                            'incremental_candidate',
                            'Mom Avg Percentile',
                            ['Mom Avg Percentile'],
                            0.2,
                        ),
                    },
                },
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            export_dir = Path(directory) / 'recherche'
            func.export_backtest_results(
                results,
                directory,
                export_name='recherche',
                export_html=False,
                export_png=False,
            )
            performance_files = list((export_dir / 'data').glob('*_performance.csv'))

        self.assertEqual(len(performance_files), 1)
        self.assertEqual(
            performance_files[0].name,
            'incremental_by_family_momentum_rank_diff_12_performance.csv',
        )
        self.assertLess(len(str(performance_files[0])), 260)


class TestReconstructionPeriodes(unittest.TestCase):
    """Vérifie la réunion de la période totale et des sous-périodes."""

    def test_score_robuste_est_calcule_sur_une_periode_courte(self):
        dates = pd.bdate_range('2020-01-02', periods=60)
        performance = pd.DataFrame({
            'Top': 100.0 * (1.0015 ** np.arange(len(dates))),
            'Worst': 100.0 * (0.9990 ** np.arange(len(dates))),
            'Bench': 100.0 * (1.0005 ** np.arange(len(dates))),
        }, index=dates)
        builder = PtfBuilder.__new__(PtfBuilder)

        period_metrics = builder._calculate_period_metrics(
            performance, period_breakpoints=[2020],
        )

        since_2020 = period_metrics.loc[
            period_metrics['period_id'].eq('since_2020'),
        ].iloc[0]
        self.assertTrue(pd.notna(since_2020['robust_score']))
        self.assertTrue(pd.notna(since_2020['top_bench_ratio']))
        self.assertTrue(pd.notna(since_2020['top_worst_ratio']))

    def test_reconstruction_reunit_total_et_sous_periode(self):
        summary = pd.DataFrame([{
            'test_path': 'unitary / Signal | level',
            'test_name': 'Signal | level',
            'test_type': 'unitary',
            'metric': 'Unitary_level_Signal',
            'start_date': '2010-01-01',
            'observation_count': 1000,
            'top_annualized_return': 0.08,
            'worst_annualized_return': 0.02,
            'bench_annualized_return': 0.05,
            'robust_score': 0.1,
        }])
        periods = pd.DataFrame([{
            'test_path': 'unitary / Signal | level',
            'test_name': 'Signal | level',
            'test_type': 'unitary',
            'metric': 'Unitary_level_Signal',
            'period_id': 'depuis_2020',
            'period_label': 'Depuis 2020',
            'active_cagr': 0.03,
            'robust_score': 0.2,
        }])

        combined = func._combine_total_and_period_metrics(summary, periods)

        self.assertEqual(combined['scope'].tolist(), ['total', 'subperiod'])
        self.assertEqual(combined['period_label'].tolist(), [
            'Période totale', 'Depuis 2020',
        ])
        self.assertEqual(combined.loc[1, 'robust_score'], 0.2)


class TestFenetresGlissantes(unittest.TestCase):
    """Vérifie les bornes communes et les métriques des fenêtres glissantes."""

    def test_fenetres_completes_sont_alignees_sur_la_fin_commune(self):
        periods = build_rolling_periods(
            '2009-01-01', '2021-12-31', window_months=60, step_months=12,
        )

        self.assertEqual(len(periods), 9)
        self.assertEqual(periods[0]['start'], '2009-01-01')
        self.assertEqual(periods[0]['end'], '2013-12-31')
        self.assertEqual(periods[-1]['start'], '2017-01-01')
        self.assertEqual(periods[-1]['end'], '2021-12-31')
        self.assertTrue(all(
            period['period_group'] == 'rolling_60m' for period in periods
        ))

    def test_metrics_locales_contiennent_les_indicateurs_principaux(self):
        dates = pd.bdate_range('2019-01-01', '2021-12-31')
        performance = pd.DataFrame({
            'Top': 100.0 * (1.0005 ** np.arange(len(dates))),
            'Worst': 100.0 * (0.9998 ** np.arange(len(dates))),
            'Bench': 100.0 * (1.0002 ** np.arange(len(dates))),
        }, index=dates)
        periods = build_rolling_periods(
            dates.min(), dates.max(), window_months=12, step_months=6,
        )
        builder = PtfBuilder.__new__(PtfBuilder)

        metrics = builder._calculate_metrics_for_periods(performance, periods)

        self.assertFalse(metrics.empty)
        self.assertSetEqual(set(metrics['period_group']), {'rolling_12m'})
        self.assertTrue(metrics['active_cagr'].notna().all())
        self.assertTrue(metrics['top_worst_cagr'].notna().all())
        self.assertTrue(metrics['top_information_ratio'].notna().all())
        self.assertTrue(metrics['top_max_drawdown'].notna().all())
        self.assertTrue(metrics['top_tracking_error'].notna().all())
        self.assertFalse(metrics['robust_score_comparable'].any())


class TestComparaisonPerformance(unittest.TestCase):
    """Vérifie le menu de périodes et le rebasage local de la comparaison."""

    @staticmethod
    def _resultat_comparaison(score):
        dates = pd.to_datetime(['2024-01-01', '2024-01-02'])
        return {
            'figure': None,
            'metadata': {'test_name': f'Signal {score}', 'metric': 'Signal'},
            'performance': pd.DataFrame({
                'Top': [100.0, 100.0 * (1 + score)],
                'Worst': [100.0, 99.0],
                'Bench': [100.0, 100.5],
            }, index=dates),
            'robust_score': score,
        }

    def test_selection_automatique_limite_les_meilleurs_tests(self):
        results = {
            'unitary': {
                'screen': pd.DataFrame(),
                'results': {
                    f'Signal {score}': self._resultat_comparaison(score)
                    for score in (0.1, 0.9, 0.5)
                },
            },
        }

        selections, ratio_definitions = func.build_performance_comparison_definitions(
            results=results, max_tests=2,
        )

        selected_paths = {selection[0] for selection in selections.values()}
        self.assertSetEqual(selected_paths, {
            'unitary / Signal 0.9', 'unitary / Signal 0.5',
        })
        self.assertEqual(len(ratio_definitions), 4)

        comparison = func.prepare_performance_comparison(
            results=results, max_tests=2,
        )
        figure = func.plot_performance_comparison(
            comparison['performance'],
            comparison['ratios'],
            benchmark_column='Benchmark',
            show_plot=False,
        )
        self.assertEqual(len(comparison['performance'].columns), 5)
        self.assertEqual(len(comparison['ratios'].columns), 4)
        self.assertEqual(len(figure.data), 7)

    def test_chaque_periode_selectionne_ses_propres_meilleurs_tests(self):
        results = {
            'unitary': {
                'screen': pd.DataFrame(),
                'results': {
                    f'Signal {score}': self._resultat_comparaison(score)
                    for score in (0.1, 0.9)
                },
            },
        }
        metrics = pd.DataFrame([
            {
                'test_path': 'unitary / Signal 0.1',
                'period_id': 'total',
                'period_label': 'Période totale',
                'actual_start_date': None,
                'actual_end_date': None,
                'robust_score': 0.1,
            },
            {
                'test_path': 'unitary / Signal 0.9',
                'period_id': 'total',
                'period_label': 'Période totale',
                'actual_start_date': None,
                'actual_end_date': None,
                'robust_score': 0.9,
            },
            {
                'test_path': 'unitary / Signal 0.1',
                'period_id': 'since_2024',
                'period_label': 'Depuis 2024',
                'actual_start_date': '2024-01-01',
                'actual_end_date': None,
                'robust_score': 0.8,
            },
            {
                'test_path': 'unitary / Signal 0.9',
                'period_id': 'since_2024',
                'period_label': 'Depuis 2024',
                'actual_start_date': '2024-01-01',
                'actual_end_date': None,
                'robust_score': 0.2,
            },
        ])

        with patch.object(func, '_comparison_metrics', return_value=metrics):
            comparisons = func.prepare_performance_comparisons_by_period(
                results=results, max_tests=1,
            )

        total_paths = {
            test_path for test_path, _ in comparisons['total'][
                'performance_selection'
            ].values()
        }
        recent_paths = {
            test_path for test_path, _ in comparisons['since_2024'][
                'performance_selection'
            ].values()
        }
        self.assertSetEqual(total_paths, {'unitary / Signal 0.9'})
        self.assertSetEqual(recent_paths, {'unitary / Signal 0.1'})
        self.assertEqual(
            comparisons['since_2024']['period']['label'], 'Depuis 2024',
        )

    def test_menu_de_periodes_rebase_performances_et_ratios(self):
        dates = pd.to_datetime(['2019-12-31', '2020-01-02', '2020-01-03'])
        performance = pd.DataFrame({
            'Top': [100.0, 110.0, 121.0],
            'Worst': [100.0, 90.0, 95.0],
            'Benchmark': [100.0, 105.0, 110.0],
        }, index=dates)
        ratios = pd.DataFrame({
            'Top / Benchmark': performance['Top'] / performance['Benchmark'],
            'Top / Worst': performance['Top'] / performance['Worst'],
        }, index=dates)

        figure = func.plot_performance_comparison(
            performance,
            ratios,
            benchmark_column='Benchmark',
            period_breakpoints=[2020],
            show_plot=False,
        )

        buttons = {
            button.label: button
            for button in figure.layout.updatemenus[0].buttons
        }
        since_2020 = buttons['Depuis 2020'].args[0]
        self.assertEqual(since_2020['x'][0][0], pd.Timestamp('2020-01-02'))
        self.assertEqual(since_2020['y'][0][0], 100.0)
        self.assertEqual(since_2020['y'][1][0], 100.0)
        self.assertEqual(since_2020['y'][2][0], 1.0)
        self.assertEqual(since_2020['y'][3][0], 1.0)
        self.assertTrue(all(trace.legend == 'legend' for trace in figure.data[:2]))
        self.assertTrue(all(trace.legend == 'legend2' for trace in figure.data[2:]))
        self.assertEqual(figure.layout.legend.font.size, 9)
        self.assertEqual(figure.layout.legend2.font.size, 9)
        self.assertEqual(figure.layout.legend.title.text, 'Performances')
        self.assertEqual(figure.layout.legend2.title.text, 'Ratios')

        figure_with_worst = func.plot_performance_comparison(
            performance,
            ratios,
            benchmark_column='Benchmark',
            show_plot=False,
            show_worst_performance=True,
        )
        self.assertEqual(len(figure_with_worst.data), 5)

    def test_periode_par_defaut_est_visible_des_l_ouverture(self):
        dates = pd.to_datetime(['2019-12-31', '2020-01-02', '2020-01-03'])
        performance = pd.DataFrame({
            'Top': [100.0, 110.0, 121.0],
            'Benchmark': [100.0, 105.0, 110.0],
        }, index=dates)
        ratios = pd.DataFrame({
            'Top / Benchmark': performance['Top'] / performance['Benchmark'],
        }, index=dates)

        figure = func.plot_performance_comparison(
            performance,
            ratios,
            benchmark_column='Benchmark',
            period_definitions=[
                {
                    'id': 'total',
                    'label': 'Période totale',
                    'start': None,
                    'end': None,
                },
                {
                    'id': 'since_2020',
                    'label': 'Depuis 2020',
                    'start': '2020-01-01',
                    'end': None,
                },
            ],
            default_period_id='since_2020',
            show_plot=False,
        )

        self.assertEqual(figure.data[0].x[0], pd.Timestamp('2020-01-02'))
        self.assertEqual(figure.data[0].y[0], 100.0)
        self.assertEqual(figure.data[2].y[0], 1.0)
        self.assertEqual(
            figure.layout.title.text,
            'Comparaison des performances | Depuis 2020',
        )
        self.assertEqual(figure.layout.updatemenus[0].active, 1)


class TestEquivalenceMoteur(unittest.TestCase):
    """Fige les positions, performances et métriques du moteur de référence."""

    def test_positions_performances_et_metriques_restent_identiques(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        with (
            warnings.catch_warnings(),
            patch('tqdm.tqdm', new=lambda iterable, **kwargs: iterable),
        ):
            warnings.simplefilter('ignore')
            benchmark_performance = func.calculate_benchmark_performance(
                screen, returns, bench=benchmark, start_date='2024-01-01',
            )
            result = func.run_top_worst_backtest(
                screen, returns, 'Signal', None,
                bench=benchmark, bench_perf=benchmark_performance,
                start_date='2024-01-01', period_breakpoints=[],
                show_plot=False, build_figure=False,
            )

        expected = {
            'performance': '448c604bccd590c6d96cbf3a719bb108929170839c00fa9a80a23a569115995f',
            'top_holdings': '838808f9e98aec40e114e15ab41a28e9ae288814aee17b6428d24f6d8ae28758',
            'worst_holdings': 'bd8406e4bb86ff63e8eea684b66fb6deb5cafc9b6b3f71ba44b10116e02732f0',
        }
        for name, digest in expected.items():
            self.assertEqual(_frame_digest(result[name]), digest, name)
        period_metrics = result['period_metrics']
        self.assertListEqual(period_metrics.columns[:16].tolist(), [
            'period_id', 'period_label', 'requested_start_date',
            'requested_end_date', 'actual_start_date', 'actual_end_date',
            'observation_count', 'years', 'top_cagr', 'worst_cagr',
            'bench_cagr', 'active_cagr', 'top_worst_cagr', 'robust_score',
            'top_bench_ratio', 'top_worst_ratio',
        ])
        self.assertEqual(period_metrics['period_id'].tolist(), ['all'])
        self.assertEqual(period_metrics['period_label'].tolist(), [
            'Échantillon complet',
        ])
        self.assertTrue(pd.notna(period_metrics.loc[0, 'robust_score']))
        expected_classic_metrics = {
            'total_return', 'annualized_return', 'annualized_volatility',
            'sharpe_ratio', 'max_drawdown', 'sortino_ratio', 'beta',
            'tracking_error', 'information_ratio',
        }
        for portfolio, metrics in result['classic_metrics'].items():
            self.assertSetEqual(set(metrics), expected_classic_metrics)
            total_return = (
                result['performance'][portfolio].iloc[-1]
                / result['performance'][portfolio].iloc[0] - 1
            )
            self.assertAlmostEqual(metrics['total_return'], total_return)

    def test_isin_peut_rester_index_du_screen_parquet(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        screen = screen.set_index('ISIN')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            performance = func.calculate_benchmark_performance(
                screen, returns, bench=benchmark, start_date='2024-01-01',
            )

        self.assertFalse(performance.empty)


class TestTrainTestRegimes(unittest.TestCase):
    """Vérifie le filtrage des breakpoints et l'absence de régimes vides en Train/Test."""

    def test_filtrage_breakpoints_exclut_les_annees_hors_fenetre(self):
        breakpoints = [2009, 2010, 2019, 2022, 2024]

        # Train (2009-02-03 -> 2021-12-31) : ni 2009 (année de départ) ni 2022/2024 (futurs).
        train_bp = func.filter_period_breakpoints(
            breakpoints, start_date='2009-02-03', end_date='2021-12-31',
        )
        self.assertEqual(train_bp, [2010, 2019])

        # Test (2022-01-04 -> 2026-09-03) : uniquement les ruptures strictement après 2022.
        test_bp = func.filter_period_breakpoints(
            breakpoints, start_date='2022-01-04', end_date='2026-09-03',
        )
        self.assertEqual(test_bp, [2024])

        # Accepte aussi des chaînes de dates ou des Timestamps.
        mixed_bp = func.filter_period_breakpoints(
            ['2010', pd.Timestamp('2019-06-01'), 2022],
            start_date='2008-01-01',
            end_date='2021-12-31',
        )
        self.assertEqual(mixed_bp, [2010, 2019])

    def test_comparaison_train_ignore_sous_periode_since_2022_vide(self):
        dates = pd.bdate_range('2018-01-02', '2021-12-31')
        performance = pd.DataFrame({
            'Top': 100.0 * (1.0004 ** np.arange(len(dates))),
            'Worst': 100.0 * (0.9998 ** np.arange(len(dates))),
            'Bench': 100.0 * (1.0002 ** np.arange(len(dates))),
        }, index=dates)
        period_metrics = pd.DataFrame([
            {
                'period_id': 'before_2019',
                'period_label': 'Avant 2019',
                'actual_start_date': '2018-01-02',
                'actual_end_date': '2018-12-31',
                'observation_count': 260,
                'robust_score': 0.3,
            },
            {
                'period_id': '2019_2021',
                'period_label': '2019-2021',
                'actual_start_date': '2019-01-01',
                'actual_end_date': '2021-12-31',
                'observation_count': 780,
                'robust_score': 0.5,
            },
            {
                'period_id': 'since_2022',
                'period_label': 'Depuis 2022',
                'actual_start_date': None,
                'actual_end_date': None,
                'observation_count': 0,
                'robust_score': float('nan'),
            },
        ])
        batch = {
            'screen': pd.DataFrame(),
            'results': {
                'Baseline': {
                    'figure': None,
                    'metadata': {'test_name': 'Baseline', 'metric': 'Score_Baseline'},
                    'performance': performance,
                    'period_metrics': period_metrics,
                    'robust_score': 0.4,
                },
                'DVD Yield FY1__diff_3': {
                    'figure': None,
                    'metadata': {
                        'test_name': 'DVD Yield FY1__diff_3',
                        'metric': 'Score_Incremental_DVD Yield FY1__diff_3',
                    },
                    'performance': performance * 1.02,
                    'period_metrics': period_metrics,
                    'robust_score': 0.6,
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            comparisons, figures = func.export_and_plot_comparisons(
                batch=batch,
                label='TRAIN',
                export_root=tmp_dir,
                export_name='TEST_RUN',
                period_breakpoints=[2019, 2022],
                max_tests=5,
                show_plot=False,
            )

        self.assertNotIn('since_2022', comparisons)
        self.assertNotIn('since_2022', figures)
        self.assertEqual(list(comparisons), ['total', 'before_2019', '2019_2021'])
        extracted = func.extract_comparison_candidates(
            comparisons['total'],
            valid_columns=['DVD Yield FY1__diff_3', 'Other'],
        )
        self.assertEqual(extracted, ['DVD Yield FY1__diff_3'])

    def test_comparaison_sans_breakpoint_ne_duplique_pas_all(self):
        dates = pd.bdate_range('2022-01-03', '2022-06-30')
        performance = pd.DataFrame({
            'Top': 100.0 * (1.0005 ** np.arange(len(dates))),
            'Worst': 100.0 * (0.9997 ** np.arange(len(dates))),
            'Bench': 100.0 * (1.0001 ** np.arange(len(dates))),
        }, index=dates)
        results = {
            'incremental': {
                'screen': pd.DataFrame(),
                'results': {
                    'Baseline': {
                        'figure': None,
                        'metadata': {'test_name': 'Baseline', 'metric': 'Score_Baseline'},
                        'performance': performance,
                        'period_metrics': pd.DataFrame([{
                            'period_id': 'all',
                            'period_label': 'Échantillon complet',
                            'actual_start_date': '2022-01-03',
                            'actual_end_date': '2022-06-30',
                            'observation_count': len(dates),
                            'robust_score': 0.2,
                        }]),
                        'robust_score': 0.2,
                    },
                },
            },
        }

        comparisons = func.prepare_performance_comparisons_by_period(
            results=results, period_breakpoints=[],
        )

        self.assertEqual(list(comparisons), ['total'])

    def test_screen_start_date_none_conserve_rebalancement_fin_decembre(self):
        screen, returns, benchmark = _deterministic_backtest_data()
        with (
            warnings.catch_warnings(),
            patch('tqdm.tqdm', new=lambda iterable, **kwargs: iterable),
        ):
            warnings.simplefilter('ignore')
            result = func.run_top_worst_backtest(
                screen, returns, 'Signal', None,
                bench=benchmark,
                start_date='2023-12-01',
                screen_start_date=None,
                period_breakpoints=[2020, 2025],
                show_plot=False,
                build_figure=False,
            )

        # Décembre 2023 (mois pair) est conservé -> investi dès janvier 2024.
        self.assertEqual(result['performance'].index.min().month, 1)
        # Les breakpoints hors fenêtre (2020 et 2025) sont filtrés.
        self.assertEqual(result['metadata']['period_breakpoints'], [])
        self.assertEqual(result['period_metrics']['period_id'].tolist(), ['all'])

    def test_tri_comparaison_par_metric_personnalise_et_taille_figure(self):
        dates = pd.bdate_range('2020-01-02', '2021-12-31')
        base_perf = pd.DataFrame({
            'Top': 100.0 * (1.0003 ** np.arange(len(dates))),
            'Worst': 100.0 * (0.9999 ** np.arange(len(dates))),
            'Bench': 100.0 * (1.0002 ** np.arange(len(dates))),
        }, index=dates)
        batch = {
            'screen': pd.DataFrame(),
            'results': {
                'Signal_A': {
                    'figure': None,
                    'metadata': {'test_name': 'Signal_A', 'metric': 'Signal_A'},
                    'performance': base_perf,
                    'robust_score': 0.9,
                    'top_annualized_return': 0.08,
                    'bench_annualized_return': 0.06,
                    'top_information_ratio': 0.4,
                    'top_max_drawdown': 0.25,
                },
                'Signal_B': {
                    'figure': None,
                    'metadata': {'test_name': 'Signal_B', 'metric': 'Signal_B'},
                    'performance': base_perf * 1.01,
                    'robust_score': 0.2,
                    'top_annualized_return': 0.12,
                    'bench_annualized_return': 0.06,
                    'top_information_ratio': 1.1,
                    'top_max_drawdown': 0.10,
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            comp_ir, figs_ir = func.export_and_plot_comparisons(
                batch=batch,
                label='TRAIN',
                export_root=tmp_dir,
                export_name='SORT_TEST',
                period_breakpoints=[],
                max_tests=1,
                sort_by='top_information_ratio',
                ascending=False,
                width=920,
                height=540,
                show_plot=False,
            )
            comp_dd, _ = func.export_and_plot_comparisons(
                batch=batch,
                label='TRAIN_DD',
                export_root=tmp_dir,
                export_name='SORT_TEST',
                period_breakpoints=[],
                max_tests=1,
                sort_by='top_max_drawdown',
                ascending=True,
                show_plot=False,
            )

        selected_ir = func.extract_comparison_candidates(
            comp_ir['total'], valid_columns=['Signal_A', 'Signal_B'],
        )
        selected_dd = func.extract_comparison_candidates(
            comp_dd['total'], valid_columns=['Signal_A', 'Signal_B'],
        )
        self.assertEqual(selected_ir, ['Signal_B'])
        self.assertEqual(selected_dd, ['Signal_B'])
        self.assertEqual(figs_ir['total'].layout.width, 920)
        self.assertEqual(figs_ir['total'].layout.height, 540)

        with self.assertRaises(KeyError):
            func.prepare_performance_comparisons_by_period(
                results={'incremental': batch},
                sort_by='metric_inexistant',
            )

    def test_missingness_plot_applique_width_et_height(self):
        screen = pd.DataFrame({
            'Date': pd.to_datetime(['2024-01-31', '2024-02-29']),
            f'Weight in {func.DEFAULT_BENCHMARK}': [1.0, 1.0],
            'Signal_X': [1.0, 2.0],
        })
        result = func.plot_variable_missingness(
            screen=screen,
            variables=['Signal_X'],
            show_plot=False,
            width=880,
            height=480,
        )
        self.assertEqual(result['figure'].layout.width, 880)
        self.assertEqual(result['figure'].layout.height, 480)


class TestAnalyseTransformationsEtCorrelations(unittest.TestCase):
    """Vérifie la décomposition period x type et les corrélations de relative returns."""

    def test_parse_et_synthese_transformations_delta_et_win_rate(self):
        metrics_df = pd.DataFrame([
            {'period_id': 'total', 'test_name': 'Baseline', 'robust_score': 0.50, 'top_max_drawdown': 0.20},
            {'period_id': 'total', 'test_name': 'DVD Yield FY1', 'robust_score': 0.60, 'top_max_drawdown': 0.18},
            {'period_id': 'total', 'test_name': 'DVD Yield FY1__diff_3', 'robust_score': 0.80, 'top_max_drawdown': 0.15},
            {'period_id': 'total', 'test_name': 'DVD Yield FY1__pct_12', 'robust_score': 0.40, 'top_max_drawdown': 0.25},
            {'period_id': 'total', 'test_name': 'CFO Ratio__rank_diff_6', 'robust_score': 0.70, 'top_max_drawdown': 0.19},
        ])

        parsed = func.parse_transformation_table(metrics_df)
        row_diff3 = parsed.loc[parsed['test_name'].eq('DVD Yield FY1__diff_3')].iloc[0]
        self.assertEqual(row_diff3['base_variable'], 'DVD Yield FY1')
        self.assertEqual(row_diff3['transform_type'], 'diff')
        self.assertEqual(row_diff3['transform_period'], 3)

        summary = func.summarize_transformations(
            metrics_df, metric='robust_score', period_id='total', vs_baseline=True,
        )
        self.assertAlmostEqual(summary['baseline_value'], 0.50)
        self.assertAlmostEqual(summary['grid_mean'].loc['diff', 3], 0.30)
        self.assertAlmostEqual(summary['grid_win_rate'].loc['diff', 3], 100.0)
        self.assertAlmostEqual(summary['grid_win_rate'].loc['pct', 12], 0.0)

        by_var = summary['by_variable'].set_index('base_variable')
        self.assertEqual(by_var.loc['DVD Yield FY1', 'n_transforms'], 3)
        self.assertAlmostEqual(by_var.loc['DVD Yield FY1', 'beat_baseline_pct'], 66.7)
        self.assertEqual(by_var.loc['DVD Yield FY1', 'best_transform'], 'diff_3')

        # Pour un drawdown (lower is better), 0.15 < 0.20 doit battre la Baseline.
        dd_summary = func.summarize_transformations(
            metrics_df, metric='top_max_drawdown', period_id='total', vs_baseline=True,
        )
        self.assertTrue(dd_summary['lower_is_better'])
        self.assertAlmostEqual(dd_summary['grid_win_rate'].loc['diff', 3], 100.0)
        self.assertAlmostEqual(dd_summary['grid_win_rate'].loc['pct', 12], 0.0)

        # Vérifie les deux figures scatter globales (variables x transforms + robustesse vs potentiel).
        fig_global = func.plot_transformation_scatter(
            metrics_df, metric='robust_score', period_id='total', vs_baseline=True, show_plot=False,
        )
        trace_names = {trace.name for trace in fig_global.data}
        self.assertSetEqual(trace_names, {'level', 'diff', 'pct', 'rank_diff'})
        self.assertEqual(
            list(fig_global.layout.yaxis.ticktext),
            ['DVD Yield FY1', 'CFO Ratio'],
        )

        fig_potential = func.plot_variable_potential_scatter(
            metrics_df, metric='robust_score', period_id='total', vs_baseline=True, show_plot=False,
        )
        self.assertGreaterEqual(len(fig_potential.data), 1)
        all_labels = [
            label for trace in fig_potential.data for label in trace.text
        ]
        self.assertSetEqual(set(all_labels), {'DVD Yield FY1', 'CFO Ratio'})

    def test_correlation_relative_returns_benchmark_et_baseline(self):
        dates = pd.bdate_range('2020-01-02', '2021-12-31')
        t = np.arange(len(dates), dtype=float)
        bench = pd.Series(100.0 * np.cumprod(1 + 0.0002 + 0.002 * np.sin(t / 15)), index=dates)
        # Baseline ajoute un alpha propre par rapport au benchmark.
        base_alpha = np.cumprod(1 + 0.0001 + 0.0015 * np.cos(t / 10))
        baseline_top = bench * base_alpha
        # Signal_Pos et Signal_Neg ont des alphas incrémentaux exactement opposés par rapport à Baseline.
        inc_wave = 0.0012 * np.sin(t / 7)
        sig_pos_top = baseline_top * np.cumprod(1 + inc_wave)
        sig_neg_top = baseline_top * np.cumprod(1 - inc_wave)
        sig_same_top = baseline_top * np.cumprod(1 + 1.5 * inc_wave)

        def _make_res(name, top_series, score):
            return {
                'figure': None,
                'metadata': {'test_name': name, 'metric': name},
                'performance': pd.DataFrame({
                    'Top': top_series,
                    'Worst': bench * 0.98,
                    'Bench': bench,
                }, index=dates),
                'robust_score': score,
            }

        batch = {
            'screen': pd.DataFrame(),
            'results': {
                'Baseline': _make_res('Baseline', baseline_top, 0.4),
                'Sig_Pos__diff_3': _make_res('Sig_Pos__diff_3', sig_pos_top, 0.8),
                'Sig_Same__diff_6': _make_res('Sig_Same__diff_6', sig_same_top, 0.7),
                'Sig_Neg__pct_3': _make_res('Sig_Neg__pct_3', sig_neg_top, 0.6),
            },
        }

        # 1. Corrélation vs Benchmark (daily, pearson & spearman)
        res_bench = func.calculate_relative_return_correlation(
            results={'incremental': batch},
            method='spearman',
            reference='benchmark',
            freq='monthly',
        )
        self.assertIn('Baseline', res_bench['correlation'].columns)
        self.assertFalse(res_bench['pairs'].empty)

        # 2. Corrélation vs Baseline (incrémental pur : Baseline est retiré, Pos vs Neg ~ -1, Pos vs Same ~ +1)
        res_base = func.calculate_relative_return_correlation(
            results={'incremental': batch},
            method='pearson',
            reference='baseline',
            freq='daily',
        )
        corr_base = res_base['correlation']
        self.assertNotIn('Baseline', corr_base.columns)
        self.assertGreater(corr_base.loc['Sig_Pos__diff_3', 'Sig_Same__diff_6'], 0.99)
        self.assertLess(corr_base.loc['Sig_Pos__diff_3', 'Sig_Neg__pct_3'], -0.99)

        # 3. Heatmap + smoke test des deux dashboards depuis un export disque
        fig = func.plot_correlation_heatmap(corr_base, show_plot=False)
        self.assertEqual(fig.data[0].zmin, -1.0)
        self.assertEqual(fig.data[0].zmax, 1.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            export_out = func.export_backtest_results(
                results={'incremental': batch},
                output_dir=tmp_dir,
                export_name='CORR_DASH',
                export_html=False,
                export_png=False,
            )
            with patch('plotly.graph_objects.Figure.show'), patch('IPython.display.display'):
                dash1 = func.launch_transformation_dashboard(export_dir=export_out['export_dir'])
                dash2 = func.launch_correlation_dashboard(export_dir=export_out['export_dir'])
            self.assertIn('controls', dash1)
            self.assertIn('controls', dash2)


if __name__ == '__main__':
    unittest.main()
