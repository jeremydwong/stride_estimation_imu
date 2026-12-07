"""Unit tests for Batch 3: Items #9 (redone trials & exclude windows) and #7
(protocol-aware alignment, inferred penalty, tcost predecessor fix, and
per-(foot, rep) tilt-compensated magnetometer heading reversal flagging).
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import brock_functions as bf
import stride_imu as imu


def _make_trialtable(n=48, distances=None):
    """Build a minimal processed condition table matching load_condition_table()."""
    if distances is None:
        # Distinctive non-uniform pattern so Needleman-Wunsch alignment is unique
        pattern = [2.5, 5.0, 7.5, 10.0, 3.0, 6.0, 8.5, 4.0]
        distances = [pattern[i % len(pattern)] for i in range(n)]
    return pd.DataFrame({
        'trial': list(range(1, n + 1)),
        'rand': list(range(1, n + 1)),
        'distance_m': [float(d) for d in distances],
        'package': ['small'] * n,
        'package_code': [2] * n,
        'pose': ['standing'] * n,
        'rep1_status': ['ok'] * n,
        'rep2_status': ['ok'] * n,
    })


def _make_measured_from_schedule(sched, t0=10.0, within_s=12.0, between_s=35.0,
                                 first_walker='a', dist_overrides=None,
                                 inferred_idx=None):
    """Build a synthetic `measured` DataFrame from an expected-like DataFrame."""
    other = {'a': 'b', 'b': 'a'}[first_walker]
    dist_overrides = dist_overrides or {}
    inferred_idx = set(inferred_idx or [])
    rows = []
    t = t0
    prev_key = None
    for idx, r in sched.iterrows():
        key = (int(r['trial']), int(r['rep']), bool(r.get('_discard_redo', False)))
        if prev_key is not None:
            t += within_s if key == prev_key else between_s
        prev_key = key
        p = first_walker if (int(r['rep']) == 1) == (int(r['bout']) == 1) else other
        stander = other if p == first_walker else first_walker
        d = float(dist_overrides.get(idx, r['distance_m']))
        row = {
            'start_s': t,
            'stop_s': t + 5.0,
            'duration_s': 5.0,
            'inferred': idx in inferred_idx,
            f'dist_left_foot_{p}': d,
            f'dist_right_foot_{p}': d * 0.98,
            f'dist_left_foot_{stander}': 0.1,
            f'dist_right_foot_{stander}': 0.1,
            'align_max_m': d,
            'walker': f'left_foot_{p}',
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _synth_mag_recording(segments, period=0.01, total_s=120.0,
                         mag_nav=(20.0, 0.0, 40.0)):
    """Build a synthetic ImuRecording with known heading (yaw_deg) and tilt
    (roll_deg, pitch_deg) on each `(t0_s, t1_s, yaw_deg, roll_deg, pitch_deg,
    w_deg_s, a_dev)` segment.

    Uses the exact `inertial.py` NED convention:
      R_bn = R_z(yaw) @ R_y(pitch) @ R_x(roll) == qua2rot(eul2qua([roll, pitch, yaw]))
      A_b = R_bn.T @ [0, 0, -GRAVITY]  (so acc_tilt(A_b) recovers roll, pitch)
      M_b = R_bn.T @ mag_nav           (so R_level @ M_b = R_z(-yaw) @ mag_nav)
    """
    n = int(round(total_s / period))
    g = imu.inertial.GRAVITY
    W = np.zeros((n, 3), float)
    A = np.tile([0.0, 0.0, -g], (n, 1))
    M = np.tile(np.asarray(mag_nav, float), (n, 1))
    g_nav = np.array([0.0, 0.0, -g])
    m_nav = np.asarray(mag_nav, float)

    for seg in segments:
        t0_s, t1_s, yaw_deg, roll_deg, pitch_deg = seg[:5]
        w_deg_s = seg[5] if len(seg) > 5 else 2.0
        a_dev = seg[6] if len(seg) > 6 else 0.0
        j0 = max(0, int(round(t0_s / period)))
        j1 = min(n, int(round(t1_s / period)))
        att = np.array([[np.radians(roll_deg), np.radians(pitch_deg),
                         np.radians(yaw_deg)]])
        R_bn = imu.inertial.qua2rot(imu.inertial.eul2qua(att)[0])
        a_b = R_bn.T @ g_nav
        if a_dev != 0.0:
            a_b = a_b * ((g + a_dev) / g)
        m_b = R_bn.T @ m_nav
        w_rad_per_sample = np.radians(w_deg_s) * period
        W[j0:j1] = [w_rad_per_sample, 0.0, 0.0]
        A[j0:j1] = a_b
        M[j0:j1] = m_b

    return SimpleNamespace(Wb=W, Ab=A, Mb=M, period=period)


class ParseTrialSpecsTests(unittest.TestCase):
    def test_empty_and_none(self):
        self.assertEqual(bf.parse_trial_specs(None), [])
        self.assertEqual(bf.parse_trial_specs([]), [])
        self.assertEqual(bf.parse_trial_specs(()), [])
        self.assertEqual(bf.parse_trial_specs(range(0)), [])

    def test_overall_ints_and_ranges(self):
        self.assertEqual(
            bf.parse_trial_specs(range(49, 54)),
            [(1, 2), (2, 2), (3, 2), (4, 2), (5, 2)],
        )
        self.assertEqual(
            bf.parse_trial_specs([1, 48, 49, 96]),
            [(1, 1), (48, 1), (1, 2), (48, 2)],
        )
        # Custom n_trials
        self.assertEqual(
            bf.parse_trial_specs([1, 10, 11, 20], n_trials=10),
            [(1, 1), (10, 1), (1, 2), (10, 2)],
        )

    def test_mixed_tuples_and_ints_dedup_preserves_order(self):
        specs = [50, (1, 2), 49, (2, 2), np.int64(3), (3, 1)]
        self.assertEqual(
            bf.parse_trial_specs(specs),
            [(2, 2), (1, 2), (3, 1)],
        )

    def test_invalid_inputs_raise_value_error(self):
        bad_cases = [
            [0],
            [97],
            [-5],
            [(0, 1)],
            [(49, 1)],
            [(1, 0)],
            [(1, 3)],
            [(1, 2, 3)],
            [(1,)],
            [True],
            [(True, 1)],
            [(1, False)],
            [1.5],
            '49',
            49,
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    bf.parse_trial_specs(bad)
        with self.assertRaises(ValueError):
            bf.parse_trial_specs([1], n_trials=0)
        with self.assertRaises(ValueError):
            bf.parse_trial_specs([11], n_trials=5)


class ExcludeWindowsTests(unittest.TestCase):
    def setUp(self):
        # 4 clean bouts at [10,15], [70,75], [130,135], [200,205]
        self.events = {
            'time_s': np.array([10., 15., 70., 75., 130., 135., 200., 205.]),
            'label': np.array(['Start', 'Stop'] * 4),
        }

    def test_default_no_exclusion(self):
        snips, rep = bf.automatically_score_movements_from_events(self.events)
        self.assertEqual(len(snips), 4)
        self.assertEqual(rep['n_excluded_events'], 0)

    def test_exclude_windows_seconds(self):
        snips, rep = bf.automatically_score_movements_from_events(
            self.events, exclude_windows=[(65.0, 80.0), (195.0, 210.0)],
            exclude_units='s')
        np.testing.assert_allclose(snips, [[10., 15.], [130., 135.]])
        self.assertEqual(rep['n_excluded_events'], 4)
        self.assertEqual(rep['n_start'], 2)
        self.assertEqual(rep['n_stop'], 2)

    def test_exclude_windows_minutes(self):
        # [1.0, 2.5] min == [60.0, 150.0] s -> drops [70,75] and [130,135]
        snips, rep = bf.automatically_score_movements_from_events(
            self.events, exclude_windows=[(1.0, 2.5)], exclude_units='min')
        np.testing.assert_allclose(snips, [[10., 15.], [200., 205.]])
        self.assertEqual(rep['n_excluded_events'], 4)

    def test_exclude_all_events_and_validation(self):
        snips, rep = bf.automatically_score_movements_from_events(
            self.events, exclude_windows=[(0.0, 300.0)])
        self.assertEqual(snips.shape, (0, 2))
        self.assertEqual(rep['n_excluded_events'], 8)
        with self.assertRaises(ValueError):
            bf.automatically_score_movements_from_events(
                self.events, exclude_windows=[(0., 10.)], exclude_units='ms')
        with self.assertRaises(ValueError):
            bf.automatically_score_movements_from_events(
                self.events, exclude_windows=[(50., 10.)])


class RedoneTrialsAlignmentTests(unittest.TestCase):
    def test_default_expected_bouts_has_no_discard_column(self):
        tt = _make_trialtable(6)
        exp = bf.expected_bouts(tt, reps=2, walkers_per_rep=2)
        self.assertNotIn('_discard_redo', exp.columns)
        self.assertEqual(len(exp), 24)

    def test_overlap_between_redo_modes_raises(self):
        tt = _make_trialtable(48)
        with self.assertRaises(ValueError):
            bf.expected_bouts(tt, redo_at_end=[49], redone_in_place=[(1, 2)])

    def test_redo_at_end_first_attempt_clicked_true(self):
        # Full 48-trial table mirroring s11_s12 trials 49..53 (rep 2 trials 1..5)
        tt = _make_trialtable(48)
        exp_sched = bf.expected_bouts(
            tt, reps=2, walkers_per_rep=2,
            redone_at_end=range(49, 54), first_attempt_clicked=True)
        self.assertIn('_discard_redo', exp_sched.columns)
        # 192 real bouts + 10 discarded bad-attempt bouts (5 trials * 2 bouts)
        self.assertEqual(len(exp_sched), 202)
        # Check bad copies sit in place at rep 2 trials 1..5 (rows 96..105)
        bad_slice = exp_sched.iloc[96:106]
        self.assertTrue(bad_slice['_discard_redo'].all())
        self.assertEqual(bad_slice['trial'].unique().tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(bad_slice['rep'].unique().tolist(), [2])
        # Check good copies appended at the end (rows 192..201) in relative order
        tail_slice = exp_sched.iloc[192:202]
        self.assertFalse(tail_slice['_discard_redo'].any())
        self.assertEqual(tail_slice['trial'].unique().tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(tail_slice['rep'].unique().tolist(), [2])

        # Simulate snips following the expanded schedule (bad attempts slightly off)
        overrides = {i: float(exp_sched.loc[i, 'distance_m']) * 0.92
                     for i in range(96, 106)}
        measured = _make_measured_from_schedule(exp_sched, dist_overrides=overrides)
        res = bf.align_snips_to_trial_table(
            {}, None, tt, measured=measured,
            redone_at_end=range(49, 54), first_attempt_clicked=True)

        aligned = res['aligned']
        self.assertEqual(len(aligned), 192)
        self.assertEqual(len(res['expected']), 192)
        self.assertEqual(len(res['missed']), 0)
        self.assertEqual(len(res['extra']), 0)
        self.assertNotIn('_discard_redo', aligned.columns)
        self.assertNotIn('_discard_redo', res['expected'].columns)
        self.assertNotIn('_discard_redo', res['discarded_redo'].columns)

        # Canonical rep_major order restored: rep 1 (trials 1..48), rep 2 (trials 1..48)
        canonical = bf.expected_bouts(tt, reps=2, walkers_per_rep=2)
        self.assertEqual(aligned['rep'].tolist(), canonical['rep'].tolist())
        self.assertEqual(aligned['trial'].tolist(), canonical['trial'].tolist())
        self.assertEqual(aligned['bout'].tolist(), canonical['bout'].tolist())

        # Discarded bad-attempt snips are #96..#105
        self.assertEqual(len(res['discarded_redo']), 10)
        self.assertEqual(res['discarded_redo']['snip'].astype(int).tolist(),
                         list(range(96, 106)))
        # Real rep 2 trials 1..5 in canonical rows 96..105 matched the tail snips #192..#201
        r2_t1_5 = aligned[(aligned['rep'] == 2) & (aligned['trial'] <= 5)]
        self.assertEqual(r2_t1_5['snip'].astype(int).tolist(),
                         list(range(192, 202)))

    def test_redo_at_end_first_attempt_clicked_false(self):
        tt = _make_trialtable(48)
        exp_sched = bf.expected_bouts(
            tt, reps=2, walkers_per_rep=2,
            redo_at_end=range(49, 54), first_attempt_clicked=False)
        self.assertIn('_discard_redo', exp_sched.columns)
        self.assertEqual(len(exp_sched), 192)
        self.assertFalse(exp_sched['_discard_redo'].any())
        # Rep 2 starts at trial 6, and trials 1..5 are at the very end
        self.assertEqual(int(exp_sched.iloc[96]['trial']), 6)
        self.assertEqual(exp_sched.iloc[182:192]['trial'].unique().tolist(),
                         [1, 2, 3, 4, 5])

        measured = _make_measured_from_schedule(exp_sched)
        res = bf.align_snips_to_trial_table(
            {}, None, tt, measured=measured,
            redo_at_end=range(49, 54), first_attempt_clicked=False)

        self.assertEqual(len(res['aligned']), 192)
        self.assertEqual(len(res['missed']), 0)
        self.assertEqual(len(res['discarded_redo']), 0)
        canonical = bf.expected_bouts(tt, reps=2, walkers_per_rep=2)
        self.assertEqual(res['aligned'][['rep', 'trial', 'bout']].values.tolist(),
                         canonical[['rep', 'trial', 'bout']].values.tolist())
        # Rep 2 trials 1..5 matched the last 10 snips (#182..#191)
        r2_t1_5 = res['aligned'][(res['aligned']['rep'] == 2)
                                 & (res['aligned']['trial'] <= 5)]
        self.assertEqual(r2_t1_5['snip'].astype(int).tolist(),
                         list(range(182, 192)))

    def test_redone_in_place_multi_trial_block_not_interleaved(self):
        tt = _make_trialtable(48)
        # Pass out-of-order block specs to confirm contiguous grouping in base order
        exp_sched = bf.expected_bouts(
            tt, reps=2, walkers_per_rep=2,
            redone_in_place=[51, 49, 50, 53, 52])
        self.assertEqual(len(exp_sched), 202)
        # Rows 96..105: entire bad block [1, 2, 3, 4, 5] with _discard_redo=True
        bad_block = exp_sched.iloc[96:106]
        self.assertTrue(bad_block['_discard_redo'].all())
        self.assertEqual(bad_block['trial'].tolist(),
                         [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        # Rows 106..115: immediately followed by entire good block [1, 2, 3, 4, 5]
        good_block = exp_sched.iloc[106:116]
        self.assertFalse(good_block['_discard_redo'].any())
        self.assertEqual(good_block['trial'].tolist(),
                         [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])

        measured = _make_measured_from_schedule(exp_sched)
        res = bf.align_snips_to_trial_table(
            {}, None, tt, measured=measured,
            redone_in_place=[49, 50, 51, 52, 53])
        self.assertEqual(len(res['aligned']), 192)
        self.assertEqual(len(res['missed']), 0)
        self.assertEqual(len(res['discarded_redo']), 10)
        self.assertEqual(res['discarded_redo']['snip'].astype(int).tolist(),
                         list(range(96, 106)))
        # Real rep 2 trials 1..5 matched snips #106..#115
        r2_t1_5 = res['aligned'][(res['aligned']['rep'] == 2)
                                 & (res['aligned']['trial'] <= 5)]
        self.assertEqual(r2_t1_5['snip'].astype(int).tolist(),
                         list(range(106, 116)))
        # Canonical order preserved
        canonical = bf.expected_bouts(tt, reps=2, walkers_per_rep=2)
        self.assertEqual(res['aligned'][['rep', 'trial', 'bout']].values.tolist(),
                         canonical[['rep', 'trial', 'bout']].values.tolist())

    def test_redone_in_place_single_trial_and_trial_major(self):
        tt = _make_trialtable(4)
        exp_sched = bf.expected_bouts(
            tt, reps=2, walkers_per_rep=2, order='trial_major',
            redone_in_place=[(2, 1)])
        # Single isolated trial forms a block of length 1: [bad, good]
        t2r1 = exp_sched[(exp_sched['trial'] == 2) & (exp_sched['rep'] == 1)]
        self.assertEqual(t2r1['_discard_redo'].tolist(), [True, True, False, False])

        measured = _make_measured_from_schedule(exp_sched)
        res = bf.align_snips_to_trial_table(
            {}, None, tt, order='trial_major', measured=measured,
            redone_in_place=[(2, 1)])
        canonical = bf.expected_bouts(tt, reps=2, walkers_per_rep=2,
                                      order='trial_major')
        self.assertEqual(res['aligned'][['trial', 'rep', 'bout']].values.tolist(),
                         canonical[['trial', 'rep', 'bout']].values.tolist())
        self.assertEqual(len(res['discarded_redo']), 2)
        self.assertEqual(len(res['missed']), 0)


class AlignmentItem7FixesTests(unittest.TestCase):
    def test_inferred_penalty_prefers_real_clicked_snip(self):
        # Two candidate snips for one expected 5.0 m bout:
        # snip 0 is inferred=True (5.0 m), snip 1 is inferred=False (4.9 m)
        matches, missed, extra = bf.align_snips_to_expected(
            measured=[5.0, 4.9], expected=[5.0],
            inferred=[True, False], inferred_penalty=0.15)
        self.assertEqual(matches, [(1, 0)])
        self.assertEqual(extra, [0])
        self.assertEqual(missed, [])

        # Reverse order: snip 0 real (4.9 m), snip 1 inferred (5.0 m) -> snip 0 wins
        matches2, _, extra2 = bf.align_snips_to_expected(
            measured=[4.9, 5.0], expected=[5.0],
            inferred=[False, True], inferred_penalty=0.15)
        self.assertEqual(matches2, [(0, 0)])
        self.assertEqual(extra2, [1])

    def test_tcost_predecessor_fix_penalizes_skipped_snip_jump(self):
        # Expected: 1 trial with 2 bouts [5.0, 5.0] (same_trial = [False, True])
        # Snip 0 (t=100s, d=5.0m): real bout 1
        # Snip 1 (t=112s, d=4.4m): real bout 2 (dt from snip 0 = 12s -> tcost=0)
        # Snip 2 (t=140s, d=0.5m): stray click between bout 2 and return walk
        # Snip 3 (t=150s, d=5.0m): return walk (dt from snip 2 = 10s, BUT dt from snip 0 = 50s!)
        # Under the old times[i-1]-times[i-2] bug, jumping from snip 0 to snip 3
        # paid tcost(10s)=0 and beat snip 1 (dcost 0.12 vs 0.0)!
        # With last_snip, jumping to snip 3 sees prev=0 -> dt=50s -> heavy penalty,
        # so snip 1 wins!
        matches, missed, extra = bf.align_snips_to_expected(
            measured=[5.0, 4.4, 0.5, 5.0],
            expected=[5.0, 5.0],
            times=[100.0, 112.0, 140.0, 150.0],
            same_trial=[False, True],
            spacing={'within_trial_s': 13.0, 'between_trial_s': 40.0},
            time_weight=0.6,
        )
        self.assertEqual(matches, [(0, 0), (1, 1)])
        self.assertEqual(missed, [])
        self.assertEqual(extra, [2, 3])

    def test_bout1_missed_does_not_charge_tcost_against_previous_trial(self):
        # Trial 1: 8.0m (matched to snips 0, 1 at t=100, 120)
        # Trial 2: 2.5m (bout 1 MISSED; bout 2 is snip 2 at t=200, 80s after T1 b2!)
        # If bout 2 were penalized against T1 b2 (dt=80s -> tcost=1.22 > gap 0.9),
        # the aligner would wrongly drop snip 2 as missed+extra instead of matching it!
        matches, missed, extra = bf.align_snips_to_expected(
            measured=[8.0, 8.0, 2.5],
            expected=[8.0, 8.0, 2.5, 2.5],
            times=[100.0, 120.0, 200.0],
            same_trial=[False, True, False, True],
            spacing={'within_trial_s': 13.0, 'between_trial_s': 40.0},
            time_weight=0.6,
        )
        # Must match all 3 snips (leaving only one of T2's bouts missed, never 2 missed!)
        self.assertEqual(len(matches), 3)
        self.assertEqual(len(extra), 0)
        self.assertEqual(len(missed), 1)

    def test_exact_dp_preserves_optimal_substructure_with_paired_time_cost(self):
        # Directly reproduces s07_s08 T37-T39 r2 (3 consecutive 2.5 m trials,
        # 6 snips where snip 0 is isolated, snip 1 is isolated, snips 2+3 are a
        # clean 17.7s pair, snips 4+5 are a clean 18.7s pair).
        # A greedy last_snip DP chooses snip 0->T37b1, snip 1->T38b1 at (i=2,j=T38b1),
        # poisoning T38b2 with dt=85s and dropping snips 4 & 5 (4 matches, 2 missed!).
        # Exact Bellman-optimal DP must match 5 bouts (1->T37b1, 2->T38b1, 3->T38b2,
        # 4->T39b1, 5->T39b2) with only 1 missed and 1 extra!
        obs_b = [2.06, 2.43, 1.93, 3.30, 2.11, 2.34]
        obs_a = [3.84, 1.98, 2.09, 3.20, 7.02, 3.63]
        # Rep 2 protocol: b1=B, b2=A for each of 3 trials
        measured_2d = np.column_stack([obs_b, obs_a, obs_b, obs_a, obs_b, obs_a])
        matches, missed, extra = bf.align_snips_to_expected(
            measured=measured_2d,
            expected=[2.5] * 6,
            times=[7495.1, 7558.0, 7625.6, 7643.2, 7675.2, 7693.9],
            same_trial=[False, True, False, True, False, True],
            spacing={'within_trial_s': 13.0, 'between_trial_s': 40.0},
            time_weight=0.6,
        )
        self.assertEqual(len(matches), 5)
        self.assertEqual(len(missed), 1)
        self.assertEqual(len(extra), 1)
        # Both complete pairs (2,3) and (4,5) must be matched intact
        m_dict = dict(matches)
        self.assertEqual(m_dict[2] + 1, m_dict[3])
        self.assertEqual(m_dict[4] + 1, m_dict[5])

    def test_protocol_walker_scoring_reproduces_t45_r1_b2_87_vs_88(self):
        # Reproduce exact s07_s08 T45 r1 b2 scenario:
        # Target = 5.5 m, Rep 1: first_walker='a' -> bout 1 = A, bout 2 = B.
        # Snip 0 (#86, t=100s): Person A walks 5.45 m, Person B stands 0.10 m (real)
        # Snip 1 (#87, t=113s): Person A stands 0.15 m, Person B walks 4.31 m (real)
        # Snip 2 (#88, t=125s): Person A walks back 5.48 m, Person B moves 3.59 m (inferred=True)
        # Note: snip #88's align_max_m (5.48 m, from Person A!) is closer to 5.5 m
        # than #87's 4.31 m, and even close in time!
        tt = _make_trialtable(1, distances=[5.5])
        measured = pd.DataFrame({
            'start_s': [100.0, 113.0, 125.0],
            'stop_s': [106.0, 119.0, 131.0],
            'duration_s': [6.0, 6.0, 6.0],
            'inferred': [False, False, True],
            'dist_left_foot_a': [5.45, 0.15, 5.48],
            'dist_right_foot_a': [5.30, 0.10, 5.35],
            'dist_left_foot_b': [0.10, 4.31, 3.59],
            'dist_right_foot_b': [0.08, 4.20, 3.40],
            'align_max_m': [5.45, 4.31, 5.48],
            'walker': ['left_foot_a', 'left_foot_b', 'left_foot_a'],
        })
        # With first_walker='a', bout 2 scores strictly against Person B (4.31 vs 3.59),
        # plus inferred_penalty & tcost predecessor fix -> #87 (snip 1) decisively wins!
        res = bf.align_snips_to_trial_table(
            {}, None, tt, reps=1, walkers_per_rep=2, measured=measured,
            first_walker='a')
        self.assertEqual(res['aligned']['snip'].astype(int).tolist(), [0, 1])
        self.assertEqual(res['extra'].index.tolist(), [2])

        # Even if #88 were NOT inferred and time_weight=0, first_walker='a' alone
        # makes Person B's 4.31 m beat Person B's 3.59 m!
        measured_no_inf = measured.assign(inferred=[False, False, False])
        res_proto_only = bf.align_snips_to_trial_table(
            {}, None, tt, reps=1, walkers_per_rep=2, measured=measured_no_inf,
            first_walker='a', time_weight=0.0)
        self.assertEqual(res_proto_only['aligned']['snip'].astype(int).tolist(), [0, 1])

        # Contrast: without first_walker (1-D align_max_m) and time_weight=0, #88 hijacks bout 2
        res_old = bf.align_snips_to_trial_table(
            {}, None, tt, reps=1, walkers_per_rep=2, measured=measured_no_inf,
            first_walker=None, time_weight=0.0)
        self.assertEqual(res_old['aligned']['snip'].astype(int).tolist(), [0, 2])

    def test_first_walker_fallback_and_validation(self):
        tt = _make_trialtable(1, distances=[5.0])
        # Measured table with no per-foot columns falls back cleanly to align_max_m
        measured = pd.DataFrame({
            'start_s': [10.0, 22.0],
            'stop_s': [15.0, 27.0],
            'duration_s': [5.0, 5.0],
            'inferred': [False, False],
            'align_max_m': [5.0, 4.9],
            'walker': ['left_foot_a', 'left_foot_b'],
        })
        res = bf.align_snips_to_trial_table(
            {}, None, tt, reps=1, walkers_per_rep=2, measured=measured,
            first_walker='a')
        self.assertEqual(res['aligned']['snip'].astype(int).tolist(), [0, 1])

        with self.assertRaises(ValueError):
            bf.align_snips_to_trial_table(
                {}, None, tt, reps=1, measured=measured, first_walker='c')


class ReversedHeadingFlagTests(unittest.TestCase):
    def test_tilt_comp_mag_az_invariant_to_tilt(self):
        # Level recording vs tilted (roll=25 deg, pitch=-18 deg) at same yaw=+120 deg
        rec_level = _synth_mag_recording([(1.0, 3.0, 120.0, 0.0, 0.0)], total_s=5.0)
        rec_tilted = _synth_mag_recording([(1.0, 3.0, 120.0, 25.0, -18.0)], total_s=5.0)
        az_level = bf._tilt_comp_mag_az(rec_level, 100, 300, 0.01)
        az_tilted = bf._tilt_comp_mag_az(rec_tilted, 100, 300, 0.01)
        self.assertAlmostEqual(az_level, az_tilted, places=5)

        # Reversed yaw (-60 deg) is exactly 180 deg away
        rec_rev = _synth_mag_recording([(1.0, 3.0, -60.0, -20.0, 15.0)], total_s=5.0)
        az_rev = bf._tilt_comp_mag_az(rec_rev, 100, 300, 0.01)
        diff = abs(((az_rev - az_level + 180.0) % 360.0) - 180.0)
        self.assertAlmostEqual(diff, 180.0, places=5)

    def test_tilt_comp_mag_az_fallback_threshold_and_edge_cases(self):
        # Motion between strict (30 deg/s, 1 m/s^2) and fallback (60 deg/s, 2 m/s^2)
        rec_fb = _synth_mag_recording(
            [(1.0, 3.0, 120.0, 10.0, -10.0, 45.0, 1.5)], total_s=5.0)
        rec_ref = _synth_mag_recording(
            [(1.0, 3.0, 120.0, 10.0, -10.0, 0.0, 0.0)], total_s=5.0)
        az_fb = bf._tilt_comp_mag_az(rec_fb, 100, 300, 0.01)
        az_ref = bf._tilt_comp_mag_az(rec_ref, 100, 300, 0.01)
        self.assertTrue(np.isfinite(az_fb))
        # Slight tilt scaling from a_dev=1.5 shifts tilt slightly, still close
        diff = abs(((az_fb - az_ref + 180.0) % 360.0) - 180.0)
        self.assertLess(diff, 15.0)

        # Too active even for fallback -> NaN
        rec_fast = _synth_mag_recording(
            [(1.0, 3.0, 120.0, 0.0, 0.0, 90.0, 3.0)], total_s=5.0)
        self.assertTrue(np.isnan(bf._tilt_comp_mag_az(rec_fast, 100, 300, 0.01)))

        # Fewer than 3 samples -> NaN
        self.assertTrue(np.isnan(bf._tilt_comp_mag_az(rec_ref, 100, 102, 0.01)))

        # Mb is None -> NaN
        rec_no_mb = SimpleNamespace(Wb=rec_ref.Wb, Ab=rec_ref.Ab, Mb=None, period=0.01)
        self.assertTrue(np.isnan(bf._tilt_comp_mag_az(rec_no_mb, 100, 300, 0.01)))

    def test_flag_reversed_headings_per_foot_rep_zero_false_positives(self):
        # Rep 1 walks +120 deg (5 bouts, bout index 2 is REVERSED at -60 deg)
        # Rep 2 walks -60 deg (opposite hallway direction, 5 bouts, all outbound!)
        # Plus 1 missed bout in Rep 1.
        rep1_segs = [
            (2.0, 6.0, 120.0, 15.0, -10.0),
            (10.0, 14.0, 122.0, -12.0, 8.0),
            (18.0, 22.0, -60.0, 20.0, -15.0),   # REVERSED!
            (26.0, 30.0, 118.0, -5.0, 12.0),
            (34.0, 38.0, 121.0, 8.0, -6.0),
        ]
        rep2_segs = [
            (50.0, 54.0, -60.0, 10.0, -10.0),
            (58.0, 62.0, -58.0, -15.0, 5.0),
            (66.0, 70.0, -62.0, 18.0, 12.0),
            (74.0, 78.0, -59.0, -8.0, -14.0),
            (82.0, 86.0, -61.0, 5.0, 9.0),
        ]
        segs = rep1_segs + rep2_segs
        feet = {
            'left_foot_a': _synth_mag_recording(segs, total_s=100.0),
            'right_foot_a': _synth_mag_recording(segs, total_s=100.0),
        }
        rows = []
        for k, (t0, t1, *_rest) in enumerate(rep1_segs, start=1):
            rows.append({'trial': k, 'rep': 1, 'bout': 1, 'walker': 'left_foot_a',
                         'start_s': t0 - 0.5, 'stop_s': t1 + 0.5,
                         'gait_start_s': t0, 'gait_end_s': t1})
        # Missed bout in rep 1
        rows.append({'trial': 6, 'rep': 1, 'bout': 1, 'walker': '',
                     'start_s': np.nan, 'stop_s': np.nan,
                     'gait_start_s': np.nan, 'gait_end_s': np.nan})
        for k, (t0, t1, *_rest) in enumerate(rep2_segs, start=1):
            rows.append({'trial': k, 'rep': 2, 'bout': 2, 'walker': 'right_foot_a',
                         'start_s': t0, 'stop_s': t1,
                         'gait_start_s': np.nan, 'gait_end_s': np.nan})
        aligned = pd.DataFrame(rows)

        out = bf.flag_reversed_headings(feet, aligned)
        self.assertEqual(str(out['heading_reversed'].dtype), 'boolean')

        # Only row 2 (Rep 1, Trial 3) should be flagged!
        flagged = out.index[out['heading_reversed'].fillna(False)].tolist()
        self.assertEqual(flagged, [2])
        self.assertAlmostEqual(out.loc[2, 'heading_dev_deg'], 180.0, delta=3.0)

        # All other matched Rep 1 and Rep 2 bouts have < 5 deg deviation & False
        for i in [0, 1, 3, 4, 6, 7, 8, 9, 10]:
            self.assertFalse(bool(out.loc[i, 'heading_reversed']))
            self.assertLess(out.loc[i, 'heading_dev_deg'], 5.0)

        # Missed row 5 has NaN / pd.NA
        self.assertTrue(np.isnan(out.loc[5, 'heading_dev_deg']))
        self.assertTrue(pd.isna(out.loc[5, 'heading_reversed']))

    def test_flag_reversed_headings_graceful_when_mb_none_or_too_few_bouts(self):
        aligned = pd.DataFrame({
            'trial': [1, 2], 'rep': [1, 1], 'bout': [1, 1],
            'walker': ['left_foot_a', 'left_foot_a'],
            'start_s': [2.0, 10.0], 'stop_s': [6.0, 14.0],
        })
        # Mb is None (e.g. synthetic SimpleNamespace without magnetometer)
        feet_no_mb = {'left_foot_a': SimpleNamespace(period=0.01)}
        out1 = bf.flag_reversed_headings(feet_no_mb, aligned)
        self.assertTrue(out1['heading_dev_deg'].isna().all())
        self.assertTrue(out1['heading_reversed'].isna().all())

        # Valid Mb, but only 2 bouts (< 3 required per group) -> NaN / pd.NA
        rec = _synth_mag_recording([(2.0, 6.0, 120.0, 0.0, 0.0),
                                    (10.0, 14.0, 120.0, 0.0, 0.0)], total_s=20.0)
        out2 = bf.flag_reversed_headings({'left_foot_a': rec}, aligned)
        self.assertTrue(out2['heading_dev_deg'].isna().all())
        self.assertTrue(out2['heading_reversed'].isna().all())

    def test_add_gait_timing_populates_heading_columns(self):
        # Verify add_gait_timing calls flag_reversed_headings at the end
        segs = [
            (2.0, 6.0, 120.0, 0.0, 0.0),
            (10.0, 14.0, 120.0, 0.0, 0.0),
            (18.0, 22.0, -60.0, 0.0, 0.0),
            (26.0, 30.0, 120.0, 0.0, 0.0),
        ]
        rec = _synth_mag_recording(segs, total_s=40.0)
        feet = {'left_foot_a': rec, 'right_foot_a': rec}
        aligned = pd.DataFrame({
            'trial': [1, 2, 3, 4], 'rep': [1, 1, 1, 1], 'bout': [1, 1, 1, 1],
            'distance_m': [5.0] * 4,
            'walker': ['left_foot_a'] * 4,
            'start_s': [2.0, 10.0, 18.0, 26.0],
            'stop_s': [6.0, 14.0, 22.0, 30.0],
        })
        # Mock bout_sync_strides_steps to avoid heavy mechanization on synthetic static data
        fake_r = {
            't0_abs': 200, 'end_abs': 600, 'stop_found': True,
            'end_extended_s': 0.0, 'walkback_cut': False, 'chain_back_s': 0.0,
            'n_steps': 6, 'steps': {'time': np.ones(6), 'n_same_foot_skips': 0},
        }
        call_idx = {'i': 0}

        def fake_bout(pairs, subj, j0, j1, period, **kw):
            r = dict(fake_r)
            r['t0_abs'], r['end_abs'] = j0, j1
            call_idx['i'] += 1
            return r

        with patch.object(bf, 'bout_sync_strides_steps', side_effect=fake_bout), \
             patch.object(imu, 'overhead_travel',
                          return_value={'mean': 5.0, 'came_back': False}), \
             patch.object(imu, 'step_speed_choppiness', return_value=0.1):
            out = bf.add_gait_timing(feet, aligned)

        self.assertIn('heading_dev_deg', out.columns)
        self.assertIn('heading_reversed', out.columns)
        self.assertEqual(out['heading_reversed'].tolist(),
                         [False, False, True, False])

    def test_bout_title_includes_reversed_heading_warning(self):
        base = {
            'rep': 1, 'bout': 2, 'walker': 'left_foot_b',
            'participant_id': 's08', 'imu_person': 'B',
            'distance_m': 5.0, 'align_max_m': 5.1, 'inferred': False,
        }
        t_rev = bf._bout_title({**base, 'heading_reversed': True,
                                'heading_dev_deg': 164.7}, walked_m=4.8)
        self.assertIn('[reversed heading 165 deg - check direction]', t_rev)

        t_rev_nodeg = bf._bout_title({**base, 'heading_reversed': True,
                                      'heading_dev_deg': np.nan})
        self.assertIn('[reversed heading - check direction]', t_rev_nodeg)

        t_ok = bf._bout_title({**base, 'heading_reversed': False,
                               'heading_dev_deg': 8.2}, walked_m=4.8)
        self.assertNotIn('reversed heading', t_ok)

        t_na = bf._bout_title({**base, 'heading_reversed': pd.NA})
        self.assertNotIn('reversed heading', t_na)


if __name__ == '__main__':
    unittest.main()
