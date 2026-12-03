"""Batch 2 unit tests: Items #10, #11 (per-foot W_FF/A_FF overrides in
compute_position_two_imus, FOOTFALL_OVERRIDES in brock_functions, and
step_speed_choppiness) and Item #14 (two-tier slow first-step look-back in
snug_start)."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

import stride_imu as imu
from stride_imu import inertial as I
import brock_functions as bf


def _build_walk_foot(n, swings, stance_starts, ff_indices, stance_len=15):
    """Build a synthetic FootTrajectory-like namespace for step-timing tests."""
    x = np.zeros(n)
    vm = np.zeros(n)
    for a, b, x0, x1, peak_v in swings:
        t_u = np.linspace(0.0, np.pi, b - a)
        x[a:b] = x0 + (x1 - x0) * 0.5 * (1.0 - np.cos(t_u))
        x[b:] = x1
        vm[a:b] = peak_v * np.sin(t_u)
    stat = np.zeros(n, dtype=bool)
    for s in stance_starts:
        stat[s:min(n, s + stance_len)] = True
    ffw = np.zeros(n, dtype=bool)
    for f in ff_indices:
        ffw[f] = True
    P = np.column_stack([x, np.zeros(n), np.zeros(n)])
    return NS(P=P, Vm=vm, FF_walking=ffw, stationary_periods=stat,
              euler=np.zeros((n, 3)), A=np.zeros((n, 3)))


class PerFootThresholdOverrideTests(unittest.TestCase):
    """Items #10 & #11: per-foot (W_FF, A_FF) overrides in inertial & brock_functions."""

    def test_compute_position_two_imus_respects_per_foot_overrides(self):
        """A right foot with 45 deg/s, 1.4 m/s^2 loose-shoe stance wobble misses
        (or delays) stances at default W_FF=30, A_FF=1, but detects them cleanly
        with right_W_FF=60, right_A_FF=2.0 while the left foot stays strictly at
        default W_FF=30, A_FF=1."""
        period = 0.01
        n = 360

        def make_imu(wobble_mid_deg_s=5.0, wobble_mid_a=0.0):
            W = np.zeros((n, 3))
            A = np.zeros((n, 3))
            A[:, 2] = I.GRAVITY
            W[:, 0] = np.deg2rad(5.0) * period
            # Two high-gyro swings: [60:140] and [220:300]
            swing_w = np.deg2rad(200.0) * period
            for a, b in ((60, 140), (220, 300)):
                W[a:b, 0] = swing_w
                A[a:b, 2] = I.GRAVITY + 3.0
            # Early-stance wobble at [140:175] (first 0.35 s of mid stance [140:220])
            W[140:175, 0] = np.deg2rad(wobble_mid_deg_s) * period
            A[140:175, 2] = I.GRAVITY + wobble_mid_a
            return W, A

        lW, lA = make_imu(wobble_mid_deg_s=5.0, wobble_mid_a=0.0)
        # Also give left foot a 45 deg/s blip in [180:190] to prove left keeps W_FF=30
        lW[180:190, 0] = np.deg2rad(45.0) * period
        # Right foot has 45 deg/s, 1.4 m/s^2 loose-shoe ring in [140:175]
        rW, rA = make_imu(wobble_mid_deg_s=45.0, wobble_mid_a=1.4)

        L_def, R_def = I.compute_position_two_imus(lW, lA, rW, rA, period)
        # Default W_FF=30, A_FF=1 delays right mid-stance onset from 140 to 175
        self.assertFalse(R_def.stationary_periods[140:175].any())
        self.assertTrue(R_def.stationary_periods[175:220].all())
        r_td_def = I.touchdown_map(R_def.stationary_periods, period)
        r_mid_ff_def = np.where(R_def.FF_walking)[0]
        r_mid_td_def = np.unique(r_td_def[r_mid_ff_def])
        self.assertIn(175, r_mid_td_def)

        # Per-foot override right_W_FF=60, right_A_FF=2.0 recovers exact onset at 140
        L_ov, R_ov = I.compute_position_two_imus(
            lW, lA, rW, rA, period, right_W_FF=60.0, right_A_FF=2.0)
        self.assertTrue(R_ov.stationary_periods[140:220].all())
        r_td_ov = I.touchdown_map(R_ov.stationary_periods, period)
        r_mid_td_ov = np.unique(r_td_ov[np.where(R_ov.FF_walking)[0]])
        self.assertIn(140, r_mid_td_ov)

        # Left foot stays strictly at W_FF=30 (45 deg/s blip [180:190] still False)
        self.assertFalse(L_ov.stationary_periods[180:190].any())
        np.testing.assert_array_equal(L_ov.stationary_periods, L_def.stationary_periods)
        np.testing.assert_array_equal(L_ov.FF, L_def.FF)

        # Shared W_FF/A_FF are also respected (no longer overridden by hardcoded 30/1)
        L_sh, R_sh = I.compute_position_two_imus(
            lW, lA, rW, rA, period, W_FF=60.0, A_FF=2.0)
        self.assertTrue(R_sh.stationary_periods[140:220].all())
        self.assertTrue(L_sh.stationary_periods[180:190].all())

    def test_compute_position_two_imus_default_and_override_call_args(self):
        """Verify foot_fall receives (30, 1) by default and exact per-foot values
        when overrides are supplied."""
        period = 0.01
        n = 120
        W = np.zeros((n, 3))
        A = np.zeros((n, 3))
        A[:, 2] = I.GRAVITY
        calls = []
        orig_foot_fall = I.foot_fall

        def spy_foot_fall(w, a, p, W_FF=None, A_FF=None, T_FF=None, MAX_T_FF=None):
            calls.append((W_FF, A_FF, T_FF, MAX_T_FF))
            return orig_foot_fall(w, a, p, W_FF=W_FF, A_FF=A_FF, T_FF=T_FF, MAX_T_FF=MAX_T_FF)

        with patch.object(I, 'foot_fall', side_effect=spy_foot_fall):
            I.compute_position_two_imus(W, A, W, A, period)
        # 2 initial calls via compute_position (None, None -> 30, 1) + 2 re-detection calls (30, 1)
        self.assertEqual(calls[0][:2], (None, None))
        self.assertEqual(calls[1][:2], (None, None))
        self.assertEqual(calls[2][:2], (30, 1))
        self.assertEqual(calls[3][:2], (30, 1))

        calls.clear()
        with patch.object(I, 'foot_fall', side_effect=spy_foot_fall):
            I.compute_position_two_imus(
                W, A, W, A, period,
                left_W_FF=35, left_A_FF=1.2, right_W_FF=60, right_A_FF=2.0)
        self.assertEqual(calls[0][:2], (35, 1.2))
        self.assertEqual(calls[1][:2], (60, 2.0))
        self.assertEqual(calls[2][:2], (35, 1.2))
        self.assertEqual(calls[3][:2], (60, 2.0))

    def test_footfall_overrides_mapping_and_forwarding(self):
        """bf.FOOTFALL_OVERRIDES maps 's1'->'*_a', 's2'->'*_b' and forwards to
        compute_position_two_imus in chain_back_start, find_straight_gait_window,
        and bout_sync_strides_steps."""
        orig = bf.FOOTFALL_OVERRIDES.copy()
        try:
            bf.FOOTFALL_OVERRIDES.clear()
            self.assertEqual(bf._footfall_kwargs('s1'), {})
            self.assertEqual(bf._footfall_kwargs('s2'), {})

            bf.FOOTFALL_OVERRIDES['right_foot_b'] = {'W_FF': 60, 'A_FF': 2.0}
            self.assertEqual(bf._footfall_kwargs('s1'), {})
            self.assertEqual(
                bf._footfall_kwargs('s2'),
                {'right_W_FF': 60, 'right_A_FF': 2.0},
            )

            bf.FOOTFALL_OVERRIDES['left_foot_a'] = {'W_FF': 45}
            self.assertEqual(bf._footfall_kwargs('s1'), {'left_W_FF': 45})

            # Verify forwarding across chain_back_start, find_straight_gait_window,
            # and bout_sync_strides_steps
            seen_kwargs = []
            period = 0.01

            def spy_engine(lW, lA, rW, rA, p, **kwargs):
                seen_kwargs.append(kwargs)
                m = len(lW)
                stat = np.zeros(m, dtype=bool)
                stat[:10] = True
                stat[-10:] = True
                ff = np.zeros(m, dtype=bool)
                ff[5] = True
                ff[-5] = True
                vm = np.zeros(m)
                if m > 40:
                    vm[15:35] = 1.5
                P = np.zeros((m, 3))
                P[15:, 0] = 0.6
                tr = NS(Vm=vm, P=P, FF=ff, FF_walking=ff,
                        stationary_periods=stat, euler=np.zeros((m, 3)),
                        A=np.zeros((m, 3)))
                return tr, tr

            feet = {
                ('s2', s): NS(Wb=np.zeros((1000, 3)), Ab=np.zeros((1000, 3)))
                for s in ('left', 'right')
            }
            with patch.object(bf.imu, 'compute_position_two_imus', side_effect=spy_engine):
                bf.chain_back_start(feet, 's2', 600, 600, period)
                self.assertTrue(len(seen_kwargs) >= 1)
                self.assertTrue(all(k == {'right_W_FF': 60, 'right_A_FF': 2.0}
                                    for k in seen_kwargs))

                seen_kwargs.clear()
                bf.find_straight_gait_window(feet, 's2', 500, 700, period, manual=True)
                self.assertTrue(len(seen_kwargs) >= 1)
                self.assertTrue(all(k == {'right_W_FF': 60, 'right_A_FF': 2.0}
                                    for k in seen_kwargs))

                seen_kwargs.clear()
                bf.bout_sync_strides_steps(feet, 's2', 500, 700, period, manual=True)
                self.assertTrue(len(seen_kwargs) >= 1)
                self.assertTrue(all(k == {'right_W_FF': 60, 'right_A_FF': 2.0}
                                    for k in seen_kwargs))
        finally:
            bf.FOOTFALL_OVERRIDES.clear()
            bf.FOOTFALL_OVERRIDES.update(orig)

    def test_steps_from_footfalls_keeps_gyro_accel_stationary_periods_unchanged(self):
        """Touchdown snapping in steps_from_footfalls stays strictly on
        stationary_periods (touchdown_map(info.stationary_periods, period))."""
        period = 0.01
        n = 300
        # Vm drops to 0 at sample 50, but stationary_periods starts at 75.
        # Standard gyro+accel touchdown detection must keep the touchdown at 75.
        L = _build_walk_foot(
            n, [(110, 150, 0.0, 1.2, 3.0)],
            stance_starts=[0, 150], ff_indices=[5, 155], stance_len=20)
        R = _build_walk_foot(
            n, [(10, 50, 0.0, 0.6, 3.0), (210, 250, 0.6, 1.8, 3.0)],
            stance_starts=[0, 75, 250], ff_indices=[5, 80, 255], stance_len=15)
        frame = lambda Li, Ri, *a, **k: (
            np.column_stack([np.zeros(n), Li.P[:, 0], np.zeros(n)]),
            np.column_stack([np.zeros(n), Ri.P[:, 0], np.zeros(n)]),
            (5, 5), 0.0,
        )
        with patch.object(I, '_common_frame', side_effect=frame):
            st = I.steps_from_footfalls(L, R, period, force_snap=10)
        self.assertEqual(int(st['end_idx'][0]), 75)


class SlowInitiationLookbackTests(unittest.TestCase):
    """Item #14: two-tier slow first-step look-back in snug_start."""

    def _make_pair(self, opp_disp_m, opp_peak_v=0.70, opp_span=(100, 130),
                   main_span=(140, 180), n=250):
        """Right foot makes a slow sub-threshold step during `opp_span` moving
        `opp_disp_m` metres; Left foot makes the first >= 0.90 m/s swing during
        `main_span`."""
        L = _build_walk_foot(
            n, [(main_span[0], main_span[1], 0.0, 1.0, 2.2)],
            stance_starts=[0, main_span[1]], ff_indices=[5, main_span[1] + 5])
        R = _build_walk_foot(
            n, [(opp_span[0], opp_span[1], 0.0, opp_disp_m, opp_peak_v)],
            stance_starts=[0, opp_span[1]], ff_indices=[5, opp_span[1] + 5])
        return L, R

    def test_pulls_back_onto_real_slow_opposite_foot_first_step(self):
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.70,
                               opp_span=(100, 130), main_span=(140, 180))
        # Default (opt-in off) and legacy (no period) leave start at left swing (~140)
        g_legacy, f_legacy = I.snug_start(L, R)
        self.assertEqual(f_legacy, 'left')
        self.assertGreaterEqual(g_legacy, 138)
        g_def, f_def = I.snug_start(L, R, period=0.01)
        self.assertEqual((g_def, f_def), (g_legacy, f_legacy))

        # Opt-in init_high=0.55 pulls back onto the real 0.70 m/s, 0.25 m right-foot step
        g, foot = I.snug_start(L, R, period=0.01, init_high=0.55)
        self.assertEqual(foot, 'right')
        self.assertLessEqual(g, 105)
        self.assertGreaterEqual(g, 99)

    def test_ignores_stationary_shuffle_with_small_displacement(self):
        L, R = self._make_pair(opp_disp_m=0.05, opp_peak_v=0.70,
                               opp_span=(100, 130), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, init_high=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_ignores_slow_step_too_far_before_main_swing(self):
        # Gap between 60 and 140 is 0.80 s > DEFAULT_INIT_MAX_GAP_S (0.60 s)
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.70,
                               opp_span=(30, 60), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, init_high=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_pulls_back_when_slow_step_peaks_before_g_and_settles_across_g(self):
        # Opposite foot peaks at ~134 (< g~140) and settles around 148
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.75,
                               opp_span=(120, 148), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, init_high=0.55)
        self.assertEqual(foot, 'right')
        self.assertLessEqual(g, 125)
        self.assertGreaterEqual(g, 119)

    def test_ignores_slow_step_on_same_foot(self):
        n = 250
        # Both slow step and committed swing are on the left foot
        L = _build_walk_foot(
            n, [(100, 130, 0.0, 0.25, 0.70), (140, 180, 0.25, 1.25, 2.2)],
            stance_starts=[0, 130, 180], ff_indices=[5, 132, 185])
        R = _build_walk_foot(n, [], stance_starts=[0], ff_indices=[5])
        g, foot = I.snug_start(L, R, period=0.01, init_high=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_skips_lookback_when_P_missing_or_init_high_disabled(self):
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.70,
                               opp_span=(100, 130), main_span=(140, 180))
        # Fake namespaces without P (like BoutBoundaryTests)
        g_no_p, f_no_p = I.snug_start(NS(Vm=L.Vm), NS(Vm=R.Vm), period=0.01, init_high=0.55)
        self.assertEqual(f_no_p, 'left')
        self.assertGreaterEqual(g_no_p, 138)

        # Explicitly disabled via init_high=0 / False
        g_off, f_off = I.snug_start(L, R, period=0.01, init_high=0)
        self.assertEqual((g_off, f_off), (g_no_p, f_no_p))

    def test_steps_from_footfalls_passes_period_to_snug_start(self):
        """steps_from_footfalls passes period so enabling DEFAULT_INIT_FOOTSPEED_HIGH
        captures the slow first step as step 1."""
        period = 0.01
        n = 300
        L = _build_walk_foot(
            n, [(140, 180, 0.0, 1.0, 2.2)],
            stance_starts=[0, 180], ff_indices=[5, 185], stance_len=20)
        R = _build_walk_foot(
            n, [(100, 130, 0.0, 0.30, 0.70), (190, 230, 0.30, 1.50, 2.5)],
            stance_starts=[0, 130, 230], ff_indices=[5, 135, 235], stance_len=15)
        frame = lambda Li, Ri, *a, **k: (
            np.column_stack([np.zeros(n), Li.P[:, 0], np.zeros(n)]),
            np.column_stack([np.zeros(n), Ri.P[:, 0], np.zeros(n)]),
            (5, 5), 0.0,
        )
        with patch.object(I, '_common_frame', side_effect=frame), \
             patch.object(I, 'DEFAULT_INIT_FOOTSPEED_HIGH', 0.55):
            st = I.steps_from_footfalls(L, R, period)
        self.assertEqual(st['start_snap_foot'], 'right')
        self.assertLessEqual(st['start_snap'], 105)
        self.assertEqual(list(st['leading_foot']), ['right', 'left', 'right'])


class StepSpeedChoppinessTests(unittest.TestCase):
    """step_speed_choppiness(steps) helper tests."""

    def test_short_step_trains_return_nan(self):
        for k in (0, 1, 2, 4):
            self.assertTrue(np.isnan(I.step_speed_choppiness({'frwd_speed': np.ones(k)})))
            self.assertTrue(np.isnan(I.step_speed_choppiness(np.ones(k))))

    def test_exact_formula_on_steady_and_choppy_walks(self):
        # len == 5: interior slice [2:-1] is [1.2, 1.3] -> |diff| = 0.1
        self.assertAlmostEqual(
            I.step_speed_choppiness({'frwd_speed': [0.5, 1.0, 1.2, 1.3, 0.8]}),
            0.1, places=9)
        # Sawtooth loose-shoe speeds (like s05_s06 T26 r1 b2)
        choppy = np.array([0.6, 1.1, 1.74, 0.79, 1.89, 0.87, 1.91, 0.55])
        expected = float(np.mean(np.abs(np.diff(choppy[2:-1]))))
        self.assertAlmostEqual(I.step_speed_choppiness({'frwd_speed': choppy}), expected)
        self.assertAlmostEqual(imu.step_speed_choppiness(choppy), expected)
        self.assertGreater(expected, 0.8)


if __name__ == '__main__':
    unittest.main()
