"""Unit tests for Batch 4: exclusion QC (#4), resetting excursion (#2), and
bounded G3 windows for missed trials (#1)."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
import brock_functions as bf
import stride_imu as imu


def _make_aligned_table():
    return pd.DataFrame({
        'session': ['s07_s08'] * 6,
        'trial': [1, 1, 2, 2, 3, 3],
        'rep': [1, 1, 1, 1, 1, 1],
        'bout': [1, 2, 1, 2, 1, 2],
        'participant_id': ['s07', 's08', 's07', 's08', 's07', 's08'],
        'imu_person': ['A', 'B', 'A', 'B', 'A', 'B'],
        'distance_m': [5.0, 5.0, 12.0, 12.0, 2.5, 2.5],
        'package': ['ring', 'ring', 'ring', 'ring', 'ring', 'ring'],
        'pose': ['ground', 'ground', 'held out', 'held out', 'held out', 'held out'],
        'snip': [np.nan, np.nan, 0.0, 1.0, 2.0, 3.0],
        'start_s': [np.nan, np.nan, 884.3, 911.2, 959.6, 982.1],
        'stop_s': [np.nan, np.nan, 893.1, 921.1, 966.4, 985.0],
        'duration_s': [np.nan, np.nan, 8.8, 9.9, 6.8, 2.9],
        'align_max_m': [np.nan, np.nan, 10.9, 10.6, 2.1, 2.3],
        'align_error_m': [np.nan, np.nan, -1.1, -1.4, -0.4, -0.2],
        'walker': ['', '', 'right_foot_a', 'right_foot_b', 'left_foot_a', 'left_foot_b'],
        'inferred': [False] * 6,
        'walked_m': [np.nan, np.nan, 10.7, 10.5, 2.2, 2.3],
        'gait_start_s': [np.nan, np.nan, 884.1, 911.0, 959.5, 982.0],
        'gait_duration_s': [np.nan, np.nan, 8.2, 8.9, 3.1, 2.5],
        'n_steps': [np.nan, np.nan, 14.0, 15.0, 5.0, 5.0],
        'step_speed_chop_mps': [np.nan, np.nan, 0.06, 0.07, 0.05, 0.05],
        'heading_dev_deg': [np.nan, np.nan, 5.0, 6.0, 4.0, 7.0],
        'heading_reversed': pd.Series([pd.NA, pd.NA, False, False, False, False], dtype='boolean'),
    })


class ExcludeBadTrialTests(unittest.TestCase):
    def test_save_and_apply_exclude_preserves_placeholder_and_clears_outcomes(self):
        aligned = _make_aligned_table()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'rescore.csv')
            bf.save_manual_windows(csv_path, [
                {'trial': 2, 'rep': 1, 'person': 'b',
                 'start_s': np.nan, 'stop_s': np.nan,
                 'action': 'exclude', 'note': 'Participant dropped box'},
                {'trial': 3, 'rep': 1, 'person': 'a',
                 'start_s': 960.0, 'stop_s': 966.0,
                 'action': 'rescore', 'note': 'trimmed early'},
            ])
            saved = pd.read_csv(csv_path)
            self.assertIn('action', saved.columns)
            self.assertIn('note', saved.columns)

            out = bf.apply_manual_rescore(aligned, csv_path)
            self.assertEqual(len(out), 6)  # placeholder row kept!
            # Row 0-1: untouched missed bouts
            self.assertEqual(out.loc[0, 'qc_status'], 'missed')
            self.assertEqual(out.loc[1, 'qc_status'], 'missed')
            # Row 2: untouched ok bout
            self.assertEqual(out.loc[2, 'qc_status'], 'ok')
            self.assertEqual(out.loc[2, 'qc_note'], '')
            # Row 3 (T2 r1 b2, person B): EXCLUDED, metadata preserved, outcomes NaN
            self.assertEqual(out.loc[3, 'qc_status'], 'excluded')
            self.assertEqual(out.loc[3, 'qc_note'], 'Participant dropped box')
            self.assertEqual(out.loc[3, 'participant_id'], 's08')
            self.assertEqual(out.loc[3, 'distance_m'], 12.0)
            self.assertEqual(out.loc[3, 'pose'], 'held out')
            self.assertTrue(bool(out.loc[3, 'manual']))
            for col in ('start_s', 'stop_s', 'walked_m', 'gait_duration_s',
                        'n_steps', 'step_speed_chop_mps', 'heading_dev_deg'):
                self.assertTrue(pd.isna(out.loc[3, col]), f'{col} not cleared')
            self.assertTrue(pd.isna(out.loc[3, 'heading_reversed']))
            # Row 4 (T3 r1 b1): manual_rescored
            self.assertEqual(out.loc[4, 'qc_status'], 'manual_rescored')
            self.assertEqual(out.loc[4, 'qc_note'], 'trimmed early')
            self.assertAlmostEqual(out.loc[4, 'start_s'], 960.0)

    def test_legacy_five_column_rescore_csv_remains_backward_compatible(self):
        aligned = _make_aligned_table()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'legacy.csv')
            # Write legacy 5-column CSV directly
            pd.DataFrame([
                {'trial': 2, 'rep': 1, 'person': 'b', 'start_s': np.nan, 'stop_s': np.nan},
                {'trial': 3, 'rep': 1, 'person': 'a', 'start_s': 960.0, 'stop_s': 965.0},
            ]).to_csv(csv_path, index=False)
            out = bf.apply_manual_rescore(aligned, csv_path)
            self.assertEqual(out.loc[3, 'qc_status'], 'missed')
            self.assertEqual(out.loc[4, 'qc_status'], 'manual_rescored')

            # Appending an exclude record upgrades cleanly without losing legacy rows
            bf.save_manual_windows(csv_path, [
                {'trial': 3, 'rep': 1, 'person': 'b',
                 'start_s': np.nan, 'stop_s': np.nan,
                 'action': 'exclude', 'note': 'bad trial'},
            ])
            out2 = bf.apply_manual_rescore(aligned, csv_path)
            self.assertEqual(out2.loc[3, 'qc_status'], 'missed')
            self.assertEqual(out2.loc[4, 'qc_status'], 'manual_rescored')
            self.assertEqual(out2.loc[5, 'qc_status'], 'excluded')
            self.assertEqual(out2.loc[5, 'qc_note'], 'bad trial')

    def test_save_manual_windows_validates_action_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, 'bad.csv')
            with self.assertRaises(ValueError):
                bf.save_manual_windows(csv_path, [
                    {'trial': 2, 'rep': 1, 'person': 'b',
                     'start_s': 10.0, 'stop_s': 15.0, 'action': 'exclude'}
                ])
            with self.assertRaises(ValueError):
                bf.save_manual_windows(csv_path, [
                    {'trial': 2, 'rep': 1, 'person': 'b',
                     'start_s': np.nan, 'stop_s': np.nan, 'action': 'bogus'}
                ])

    def test_manual_scoring_exclude_and_clear_roundtrip(self):
        aligned = _make_aligned_table()
        fake_rec = SimpleNamespace(period=1.0 / 128.0, file_path='',
                                   Wb=np.zeros((200, 3)), Ab=np.zeros((200, 3)))
        feet = {'left_foot_a': fake_rec, 'right_foot_a': fake_rec,
                'left_foot_b': fake_rec, 'right_foot_b': fake_rec}
        with tempfile.TemporaryDirectory() as tmp:
            rcsv = os.path.join(tmp, 'rescore.csv')
            mcsv = os.path.join(tmp, 'manual_aligned.csv')
            with patch.object(bf, 'add_gait_timing', side_effect=lambda f, d, **kw: d):
                sc = bf.ManualScoring(feet, aligned, rcsv, mcsv, 's07_s08')
                sc.exclude(2, 1, 'b', reason='dropped box')
                row = sc.corrected[(sc.corrected['trial'] == 2) &
                                   (sc.corrected['bout'] == 2)].iloc[0]
                self.assertEqual(row['qc_status'], 'excluded')
                self.assertEqual(row['qc_note'], 'dropped box')
                self.assertTrue(pd.isna(row['start_s']))

                # manual_changes exposes qc_status & qc_note
                ch = bf.manual_changes(aligned, sc.corrected)
                self.assertEqual(ch.iloc[0]['qc_status'], 'excluded')
                self.assertEqual(ch.iloc[0]['qc_note'], 'dropped box')

                # Undo via clear() restores 'ok'
                sc.clear([(2, 1)])
                row2 = sc.corrected[(sc.corrected['trial'] == 2) &
                                    (sc.corrected['bout'] == 2)].iloc[0]
                self.assertEqual(row2['qc_status'], 'ok')
                self.assertAlmostEqual(row2['start_s'], 911.2)

    def test_export_omits_excluded_bouts_even_if_times_present(self):
        aligned = _make_aligned_table()
        aligned['qc_status'] = 'ok'
        aligned.loc[2, 'qc_status'] = 'excluded'  # even with finite start_s/stop_s!
        fake_rec = SimpleNamespace(period=1.0 / 128.0)
        feet = {'left_foot_a': fake_rec, 'right_foot_a': fake_rec,
                'left_foot_b': fake_rec, 'right_foot_b': fake_rec}
        called = []

        def fake_bout(pairs, subj, i0, i1, period, **kw):
            called.append((subj, i0))
            raise RuntimeError('stop after capture')

        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(bf, 'bout_sync_strides_steps', side_effect=fake_bout):
                bf.export_step_and_trajectory_tables(feet, aligned, tmp, 's07_s08')
        # Row 2 (start_s=884.3, s1) was excluded -> must NOT be processed!
        called_starts = [round(i0 / 128.0, 1) for _, i0 in called]
        self.assertNotIn(884.3, called_starts)
        self.assertIn(911.2, called_starts)


class ResettingExcursionTests(unittest.TestCase):
    def test_resets_at_sustained_rest_and_eliminates_opposite_yaw_drift(self):
        # 10 Hz synthetic: 0-2s walk1 (drifts L & R to opposite positions),
        # 2-4s rest (2.0s >= 0.75s), 4-6s walk2 (both feet travel +5.0 m in
        # their own rotated frames, where R happens to move BACK toward P[0]!)
        fs = 10
        period = 1.0 / fs
        n = 60
        vm = np.zeros(n)
        vm[0:20] = 1.5
        vm[20:40] = 0.05   # sustained rest (2.0 s)
        vm[40:60] = 1.5

        pL = np.zeros((n, 3))
        pR = np.zeros((n, 3))
        # Walk 1: L goes to +4 m, R goes to +8 m
        pL[0:20, 0] = np.linspace(0.0, 4.0, 20)
        pR[0:20, 0] = np.linspace(0.0, 8.0, 20)
        pL[20:40, 0] = 4.0
        pR[20:40, 0] = 8.0
        # Walk 2: L moves +5 m away from origin (4->9), R moves 5 m TOWARD origin (8->3)
        pL[40:60, 0] = np.linspace(4.0, 9.0, 20)
        pR[40:60, 0] = np.linspace(8.0, 3.0, 20)

        # Raw ||P(t) - P(0)|| moves in OPPOSITE directions during walk 2 (L: 4->9, R: 8->3)
        raw_L = np.linalg.norm(pL[:, :2] - pL[0, :2], axis=1)
        raw_R = np.linalg.norm(pR[:, :2] - pR[0, :2], axis=1)
        self.assertGreater(raw_L[-1] - raw_L[40], 4.0)
        self.assertLess(raw_R[-1] - raw_R[40], -4.0)

        # Resetting excursion resets at rest [20:40] -> BOTH climb cleanly 0 -> 5.0 m!
        trajs = {
            'left_foot_b': SimpleNamespace(Vm=vm, P=pL),
            'right_foot_b': SimpleNamespace(Vm=vm, P=pR),
        }
        excs = bf._resetting_horizontal_excursion(trajs, period)
        self.assertAlmostEqual(excs['left_foot_b'][30], 0.0)
        self.assertAlmostEqual(excs['right_foot_b'][30], 0.0)
        self.assertAlmostEqual(excs['left_foot_b'][-1], 5.0, places=3)
        self.assertAlmostEqual(excs['right_foot_b'][-1], 5.0, places=3)

    def test_brief_double_stance_shorter_than_quiet_s_does_not_reset(self):
        period = 0.1
        n = 30
        vm = np.full(n, 1.2)
        vm[10:13] = 0.05   # 0.3 s pause < 0.75 s -> must NOT reset!
        P = np.zeros((n, 3))
        P[:, 0] = np.linspace(0.0, 6.0, n)
        excs = bf._resetting_horizontal_excursion(
            {'left_foot_a': SimpleNamespace(Vm=vm, P=P)}, period, quiet_s=0.75)
        self.assertAlmostEqual(excs['left_foot_a'][-1], 6.0, places=3)

    def test_rescore_figure_uses_resetting_excursion_label(self):
        period = 0.1
        n = 50
        rec = SimpleNamespace(Wb=np.zeros((n, 3)), Ab=np.zeros((n, 3)), period=period)
        traj = SimpleNamespace(Vm=np.zeros(n), P=np.zeros((n, 3)))
        fig, axes = plt.subplots(3, 1)
        try:
            with patch.object(imu, 'compute_position', return_value=traj):
                bf._RescoreFigure(fig, list(axes), 1, 1, {}, 'out.csv', 's07_s08',
                                  {'left_foot_a': rec, 'right_foot_a': rec},
                                  period, n, (0.0, 5.0))
            self.assertIn('resets at rest', axes[2].get_ylabel())
        finally:
            plt.close(fig)


class RescoreBoundingWindowTests(unittest.TestCase):
    def test_missed_trial_before_first_known_opens_from_zero(self):
        # Trial 1 missed; Trial 2 is matched at [884.3, 921.1]
        aligned = _make_aligned_table()
        lo, hi = bf._rescore_window(aligned, trial=1, rep=1, pad_s=10.0,
                                    neighbor_s=60.0, duration_s=8000.0)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 921.1 + 10.0)

    def test_missed_trial_after_last_known_opens_to_recording_end(self):
        aligned = pd.DataFrame({
            'trial': [47, 47, 48, 48],
            'rep': [2, 2, 2, 2],
            'bout': [1, 2, 1, 2],
            'start_s': [7000.0, 7020.0, np.nan, np.nan],
            'stop_s': [7008.0, 7030.0, np.nan, np.nan],
        })
        lo, hi = bf._rescore_window(aligned, trial=48, rep=2, pad_s=10.0,
                                    neighbor_s=60.0, duration_s=7500.0)
        self.assertAlmostEqual(lo, 7000.0 - 10.0)
        self.assertEqual(hi, 7500.0)

    def test_missed_interior_trial_brackets_prev_and_next_known_trials(self):
        # Gap between T36 (ends 7450) and T38 (starts 7625) is 175 s (> 60 s!)
        aligned = pd.DataFrame({
            'trial': [36, 36, 37, 37, 38, 38],
            'rep': [2, 2, 2, 2, 2, 2],
            'bout': [1, 2, 1, 2, 1, 2],
            'start_s': [7414.0, 7440.0, np.nan, np.nan, 7625.0, 7643.0],
            'stop_s': [7422.0, 7450.0, np.nan, np.nan, 7630.0, 7648.0],
        })
        lo, hi = bf._rescore_window(aligned, trial=37, rep=2, pad_s=10.0,
                                    neighbor_s=60.0, duration_s=8000.0)
        self.assertAlmostEqual(lo, 7414.0 - 10.0)
        self.assertAlmostEqual(hi, 7648.0 + 10.0)

    def test_matched_trial_keeps_neighbor_margin_behavior(self):
        aligned = _make_aligned_table()
        lo, hi = bf._rescore_window(aligned, trial=2, rep=1, pad_s=10.0,
                                    neighbor_s=60.0, duration_s=8000.0)
        self.assertAlmostEqual(lo, 884.3 - 60.0)
        self.assertAlmostEqual(hi, 921.1 + 60.0)


if __name__ == '__main__':
    unittest.main()
