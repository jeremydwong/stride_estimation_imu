"""Tests for foot_fall(min_stance_s=0.05) and G5 click-to-add-missing-step."""
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import stride_imu as imu
from stride_imu import inertial as I
import brock_functions as bf


def _synth_res(period=0.01, n=400, t_ref=50, j0=1000,
               l_stat=((0, 60), (200, 260)), r_stat=((0, 60), (120, 170), (290, 350)),
               existing_ends=None, existing_leads=None):
    """Build a synthetic bout_sync_strides_steps()-like dict for G5 unit tests."""
    l_vm = np.full(n, 2.5)
    r_vm = np.full(n, 2.5)
    l_st = np.zeros(n, dtype=bool)
    r_st = np.zeros(n, dtype=bool)
    for a, b in l_stat:
        l_vm[a:b] = 0.02
        l_st[a:b] = True
    for a, b in r_stat:
        r_vm[a:b] = 0.03
        r_st[a:b] = True
    # Slight smooth ramp at landing onset of right stance [120..170]
    r_vm[118:120] = [0.40, 0.12]
    if existing_ends is None:
        existing_ends = [200, 290]
    if existing_leads is None:
        existing_leads = ['left', 'right']
    L = NS(Vm=l_vm, stationary_periods=l_st, P=np.zeros((n, 3)), A=np.zeros((n, 3)),
           FF_walking=np.zeros(n, dtype=bool), euler=np.zeros((n, 3)))
    R = NS(Vm=r_vm, stationary_periods=r_st, P=np.zeros((n, 3)), A=np.zeros((n, 3)),
           FF_walking=np.zeros(n, dtype=bool), euler=np.zeros((n, 3)))
    return {
        'period': period, 't_ref': t_ref, 't0_abs': j0 + t_ref, 'end_abs': j0 + n - 1,
        'slice': (j0, j0 + n), 't': (np.arange(n) - t_ref) * period,
        'left_info': L, 'right_info': R,
        'steps': {
            'end_idx': np.array(existing_ends, dtype=int),
            'start_idx': np.array([t_ref] + list(existing_ends[:-1]), dtype=int) if existing_ends else np.array([], int),
            'leading_foot': np.array(existing_leads),
            'time': np.full(len(existing_ends), 0.5),
            'frwd_speed': np.full(len(existing_ends), 1.0),
        },
    }


class MinStanceDurationTests(unittest.TestCase):
    def test_foot_fall_drops_mid_swing_specks_and_preserves_real_stances(self):
        # 128 Hz synthetic recording matching s05_s06 T14 r1 b1:
        # pre-walk stance [0..107], mid-swing specks at [125..129] (39 ms) and
        # [180..180] (7.8 ms), real landing stance [204..250] (359 ms).
        period = 1.0 / 128.0
        n = 320
        W = np.full((n, 3), np.deg2rad(150.0) * period)
        A = np.zeros((n, 3))
        A[:, 2] = I.GRAVITY + 3.0
        for a, b in ((0, 108), (125, 130), (180, 181), (204, 251)):
            W[a:b] = np.deg2rad(5.0) * period
            A[a:b, 2] = I.GRAVITY

        # Without min_stance_s: specks split the 758 ms swing into sub-400 ms gaps -> stance 2 missed!
        ff_raw, st_raw = I.foot_fall(W, A, period, min_stance_s=0.0)
        self.assertTrue(st_raw[125:130].all())
        self.assertTrue(st_raw[180])
        self.assertEqual(int(ff_raw[204:251].sum()), 0)

        # Default min_stance_s=0.05 drops both mid-swing specks and detects stance [204..250] cleanly!
        ff_clean, st_clean = I.foot_fall(W, A, period)
        self.assertFalse(st_clean[125:130].any())
        self.assertFalse(st_clean[180])
        self.assertTrue(st_clean[0:108].all())
        self.assertTrue(st_clean[204:251].all())
        self.assertEqual(int(ff_clean[204:251].sum()), 1)
        td = I.touchdown_map(st_clean, period)
        ff_idx = np.where(ff_clean)[0]
        self.assertIn(204, np.unique(td[ff_idx]))

    def test_foot_fall_falls_back_if_no_run_reaches_min_stance(self):
        period = 1.0 / 128.0
        n = 100
        W = np.full((n, 3), np.deg2rad(150.0) * period)
        A = np.zeros((n, 3))
        A[:, 2] = I.GRAVITY + 3.0
        W[40:42] = 0.0
        A[40:42, 2] = I.GRAVITY
        ff, stat = I.foot_fall(W, A, period, min_stance_s=0.05)
        self.assertTrue(stat[40:42].all())
        self.assertTrue(ff.any())


class G5AddStepLogicTests(unittest.TestCase):
    def tearDown(self):
        bf.MANUAL_STEPS.clear()

    def test_infers_from_succeeding_step_and_snaps_to_plateau_onset(self):
        # Missing right step at k=120 (t=+0.70s); succeeding step is left at k=200 (t=+1.50s)
        res = _synth_res(existing_ends=[200, 290], existing_leads=['left', 'right'])
        # Click slightly late inside right's stance (t=+0.82s -> k=132)
        got = bf.resolve_added_step(res, t_click_s=0.82, foot='auto', search_window_s=0.25)
        self.assertTrue(got['ok'])
        self.assertEqual(got['foot'], 'right')
        self.assertIn('succeeding left', got['inferred_from'])
        # Must snap to the ONSET (k=120, t=+0.70s), not k=132!
        self.assertEqual(got['sample_idx'], 120)
        self.assertAlmostEqual(got['t_rel_s'], 0.70, places=6)
        self.assertAlmostEqual(got['time_s'], (1000 + 120) * 0.01, places=6)

    def test_infers_from_preceding_step_when_no_succeeding_step(self):
        # Last step is left at k=200 (t=+1.50s); click after it near right stance [290..350] (t=+2.50s)
        res = _synth_res(existing_ends=[200], existing_leads=['left'])
        got = bf.resolve_added_step(res, t_click_s=2.50, foot='auto', search_window_s=0.25)
        self.assertTrue(got['ok'])
        self.assertEqual(got['foot'], 'right')
        self.assertIn('preceding left', got['inferred_from'])
        self.assertEqual(got['sample_idx'], 290)

    def test_asks_for_foot_when_no_existing_steps_then_resolves_explicit_LR(self):
        res = _synth_res(existing_ends=[], existing_leads=[])
        got_auto = bf.resolve_added_step(res, t_click_s=0.75, foot='auto', search_window_s=0.25)
        self.assertFalse(got_auto['ok'])
        self.assertTrue(got_auto['needs_foot'])

        got_r = bf.resolve_added_step(res, t_click_s=0.75, foot='R', search_window_s=0.25)
        self.assertTrue(got_r['ok'])
        self.assertEqual(got_r['foot'], 'right')
        self.assertEqual(got_r['sample_idx'], 120)

    def test_rejects_mid_swing_click_above_max_vm(self):
        res = _synth_res(existing_ends=[200, 290], existing_leads=['left', 'right'])
        # At t=+0.30s (k=80), right foot is moving at 2.5 m/s across [70..90]
        got = bf.resolve_added_step(res, t_click_s=0.30, foot='auto',
                                    search_window_s=0.10, max_vm_mps=0.50)
        self.assertFalse(got['ok'])
        self.assertFalse(got['needs_foot'])
        self.assertIn('no low velocity', got['reason'])

    def test_falls_back_to_velocity_valley_onset_when_stationary_false(self):
        # Right foot has low velocity valley [120..145] but stationary_periods is all False
        res = _synth_res(r_stat=(), existing_ends=[200], existing_leads=['left'])
        res['right_info'].Vm[120:145] = np.linspace(0.08, 0.05, 25)
        got = bf.resolve_added_step(res, t_click_s=0.80, foot='auto', search_window_s=0.25)
        self.assertTrue(got['ok'])
        self.assertEqual(got['foot'], 'right')
        self.assertEqual(got['sample_idx'], 120)

    def test_steps_from_footfalls_incorporates_extra_touchdowns(self):
        n, p = 400, 0.01
        def foot(touch, moves):
            x = np.zeros(n)
            for a, b, x0, x1 in moves:
                x[a:b] = np.linspace(x0, x1, b - a)
                x[b:] = x1
            stat = np.zeros(n, bool); ffw = np.zeros(n, bool)
            for t in touch:
                stat[t:t + 15] = True; ffw[t] = True
            return NS(P=np.c_[x, np.zeros(n), np.zeros(n)], Vm=np.zeros(n),
                      FF_walking=ffw, stationary_periods=stat, euler=np.zeros((n, 3)))
        # Right's first landing at k=100 is missing from FF_walking!
        L = foot([0, 200], [(120, 200, 0.0, 1.2)])
        R = foot([0, 300], [(20, 100, 0.0, 0.6), (220, 300, 0.6, 1.8)])
        frame = lambda Li, Ri, *a, **k: (np.c_[np.zeros(n), Li.P[:, 0], np.zeros(n)],
                                         np.c_[np.zeros(n), Ri.P[:, 0], np.zeros(n)], 0, 0.0)
        with patch.object(I, '_common_frame', side_effect=frame):
            st_before = I.steps_from_footfalls(L, R, p, force_snap=0)
            st_after = I.steps_from_footfalls(
                L, R, p, force_snap=0, extra_touchdowns={'right': [100]})
        self.assertEqual(list(st_before['leading_foot']), ['left', 'right'])
        self.assertEqual(list(st_after['leading_foot']), ['right', 'left', 'right'])
        np.testing.assert_allclose(st_after['time'], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(st_after['frwd_speed'], [0.3, 0.6, 0.6], atol=1e-9)

    def test_manual_steps_csv_persistence_and_controller_click_undo_save(self):
        with tempfile.TemporaryDirectory() as d:
            steps_csv = os.path.join(d, 'brock_s05_s06_manual_steps.csv')
            # Build minimal figure + _AddStepTrial controller
            fig, axes = plt.subplots(4, 1)
            res0 = _synth_res(existing_ends=[], existing_leads=[])
            row = pd.Series(dict(trial=14, rep=1, bout=1, walker='right_foot_a',
                                 distance_m=5.0, start_s=10.0, stop_s=14.0))
            blk = {'axes5': [axes[0], axes[0], axes[0], axes[1], axes[2], axes[3]],
                   'row': row, 'res': res0, 'ov_ax': None, 'shade': [], 'context': [5.0, 5.0]}
            saved_trials = []

            def fake_render(*args, **kwargs):
                return res0

            with patch.object(bf, '_render_inspect_block', side_effect=fake_render):
                ctrl = bf._AddStepTrial(
                    fig, feet={}, pairs={}, period=0.01, blocks=[blk],
                    prefix_seconds=5.0, ymax=(60, 4.5, 1.8),
                    initial_separation=0.2, anchor_mode='firstonly',
                    trial=14, steps_csv=steps_csv, session_tag='s05_s06',
                    search_window_s=0.25, max_vm_mps=0.50)
                ctrl.on_save = lambda t: (saved_trials.append(t) or ' ok')

                # 1) Click with 0 existing steps -> asks for L/R via TextBox (non-blocking)
                ev = NS(button=1, inaxes=axes[1], xdata=0.75, ydata=0.1)
                ctrl._on_click(ev)
                self.assertIsNotNone(ctrl._pending_click)
                self.assertEqual(ctrl.added[(1, 1, 'a')], [])

                # 2) Submit 'R' in the TextBox -> resolves pending click immediately
                ctrl._on_foot_submit('R')
                self.assertIsNone(ctrl._pending_click)
                self.assertEqual(len(ctrl.added[(1, 1, 'a')]), 1)
                self.assertEqual(ctrl.added[(1, 1, 'a')][0][0], 'right')
                self.assertAlmostEqual(ctrl.added[(1, 1, 'a')][0][1], 11.20, places=4)

                # 3) Undo removes it; re-click + save writes CSV and updates MANUAL_STEPS
                ctrl.undo()
                self.assertEqual(ctrl.added[(1, 1, 'a')], [])
                ctrl._on_click(ev)
                ctrl.save()
                self.assertTrue(os.path.exists(steps_csv))
                self.assertEqual(saved_trials, [14])
                self.assertIn((14, 1, 'a'), bf.MANUAL_STEPS)
                self.assertEqual(len(bf.MANUAL_STEPS[(14, 1, 'a')]), 1)

                # 4) Delete clears CSV & MANUAL_STEPS
                n_del = bf.delete_manual_steps(steps_csv, [(14, 1)])
                self.assertEqual(n_del, 1)
                self.assertNotIn((14, 1, 'a'), bf.MANUAL_STEPS)
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
