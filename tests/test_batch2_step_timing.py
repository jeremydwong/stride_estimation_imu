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

        # Opt-in slow_first_step_mps=0.55 pulls back onto the real 0.70 m/s, 0.25 m right-foot step
        g, foot = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.55)
        self.assertEqual(foot, 'right')
        self.assertLessEqual(g, 105)
        self.assertGreaterEqual(g, 99)

    def test_ignores_stationary_shuffle_with_small_displacement(self):
        L, R = self._make_pair(opp_disp_m=0.05, opp_peak_v=0.70,
                               opp_span=(100, 130), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_ignores_slow_step_too_far_before_main_swing(self):
        # Gap between 60 and 140 is 0.80 s > default slow_first_step_max_gap_s (0.60 s)
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.70,
                               opp_span=(30, 60), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_pulls_back_when_slow_step_peaks_before_g_and_settles_across_g(self):
        # Opposite foot peaks at ~134 (< g~140) and settles around 148
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.75,
                               opp_span=(120, 148), main_span=(140, 180))
        g, foot = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.55)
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
        g, foot = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.55)
        self.assertEqual(foot, 'left')
        self.assertGreaterEqual(g, 138)

    def test_skips_lookback_when_P_missing_or_disabled(self):
        L, R = self._make_pair(opp_disp_m=0.25, opp_peak_v=0.70,
                               opp_span=(100, 130), main_span=(140, 180))
        # Fake namespaces without P (like BoutBoundaryTests)
        g_no_p, f_no_p = I.snug_start(NS(Vm=L.Vm), NS(Vm=R.Vm), period=0.01, slow_first_step_mps=0.55)
        self.assertEqual(f_no_p, 'left')
        self.assertGreaterEqual(g_no_p, 138)

        # Explicitly disabled via slow_first_step_mps=0 (and no lookalike module global)
        g_off, f_off = I.snug_start(L, R, period=0.01, slow_first_step_mps=0.0)
        self.assertEqual((g_off, f_off), (g_no_p, f_no_p))
        self.assertFalse(hasattr(I, 'DEFAULT_INIT_FOOTSPEED_HIGH'))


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


class MidstancePeakSwingTests(unittest.TestCase):
    """midstance_steps_peak_swing() & SVG draw_step_speed overlay tests."""

    def test_recovers_exact_steady_step_speed_independent_of_footfall_delay(self):
        period = 0.01  # 100 Hz
        n = 600
        # Realistic walk from standing at y=0: L takes 0.70 m first step, then
        # steady 1.40 m strides (step length = 0.70 m, step time = 0.50 s -> 1.40 m/s)
        L_swings = [(100, 150, 0.0, 0.7, 2.5), (200, 250, 0.7, 2.1, 4.4),
                    (300, 350, 2.1, 3.5, 4.4), (400, 450, 3.5, 4.9, 4.4)]
        R_swings = [(150, 200, 0.0, 1.4, 4.4), (250, 300, 1.4, 2.8, 4.4),
                    (350, 400, 2.8, 4.2, 4.4), (450, 500, 4.2, 5.6, 4.4)]
        L = _build_walk_foot(n, L_swings, stance_starts=[0], ff_indices=[5])
        R = _build_walk_foot(n, R_swings, stance_starts=[0], ff_indices=[5])

        ms = imu.midstance_steps_peak_swing(L, R, period, start_snap=80)
        self.assertEqual(len(ms['peak_idx']), 8)
        self.assertEqual(len(ms['frwd_speed']), 7)
        self.assertEqual(ms['n_same_foot_skips'], 0)
        np.testing.assert_allclose(ms['time'], 0.50, atol=0.01)
        # First peak-to-peak step ramps up (~1.05 m/s), steady steps are exact 1.40 m/s
        self.assertAlmostEqual(ms['frwd_speed'][0], 1.05, delta=0.03)
        np.testing.assert_allclose(ms['frwd_speed'][1:], 1.40, atol=0.03)
        self.assertLess(imu.step_speed_choppiness(ms), 0.01)

    def test_draw_step_speed_plots_labeled_midstance_overlay(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        data = {
            'period': 0.01, 't_ref': 10,
            'steps': {'end_idx': np.array([60, 110, 160]),
                      'frwd_speed': np.array([0.8, 1.4, 1.5])},
            'midstance_steps': {'end_idx': np.array([85.0, 135.0]),
                                'frwd_speed': np.array([1.1, 1.45])},
        }
        imu.draw_step_speed(ax, data)
        labels = [ln.get_label() for ln in ax.lines if not ln.get_label().startswith('_')]
        self.assertIn('foot-flat step speed', labels)
        self.assertIn('mid-stance (peak swing)', labels)
        plt.close(fig)

        # Graceful when midstance_steps is omitted
        fig2, ax2 = plt.subplots()
        data2 = {k: v for k, v in data.items() if k != 'midstance_steps'}
        imu.draw_step_speed(ax2, data2)
        labels2 = [ln.get_label() for ln in ax2.lines if not ln.get_label().startswith('_')]
        self.assertEqual(labels2, ['foot-flat step speed'])
        plt.close(fig2)


class InitialTiltAndForwardDistanceTests(unittest.TestCase):
    """Initial gravity tilt alignment (no standing-foot backward drift) & 4th SVG subplot."""

    def test_pitched_stationary_foot_has_no_backward_drift(self):
        # Simulate a shoe-mounted IMU pitched 15 deg at rest for 2.0 s (like the
        # non-stepping first foot waiting through the other foot's first step).
        period = 1.0 / 128.0
        n = int(2.0 / period)
        pitch = np.radians(15.0)
        roll = np.radians(7.0)
        R_true = I.qua2rot(I.eul2qua(np.array([[roll, pitch, 0.0]]))[0])
        g_body = R_true.T @ np.array([0.0, 0.0, -I.GRAVITY])
        W = np.zeros((n, 3))
        A = np.tile(g_body, (n, 1))

        # Old flat start [1,0,0,0] creates a large spurious velocity/position drift
        flat = I.compute_position(W, A, period, init_tilt=False)
        # Fixed gravity-leveled start eliminates it completely
        leveled = I.compute_position(W, A, period, init_tilt=True)
        self.assertGreater(float(np.max(flat.Vm)), 0.05)
        self.assertLess(float(np.max(leveled.Vm)), 1e-6)
        self.assertLess(float(np.max(np.linalg.norm(leveled.P[:, :2], axis=1))), 1e-6)

    def test_make_bout_axes_includes_forward_distance_subplot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(10, 6))
        gs = fig.add_gridspec(1, 1)
        axes = imu.make_bout_axes(fig, gs[0])
        self.assertEqual(len(axes), 6)
        ax_dist = axes[5]
        n = 100
        y = np.linspace(0.0, 5.0, n)
        data = {
            'period': 0.05, 't_ref': 10, 'initial_separation': 0.2,
            'sides': {'left': {'ff_idx': np.array([10, 50, 90])},
                      'right': {'ff_idx': np.array([10, 30, 70, 95])}},
            'steps': {'start_snap': 10, 'start_snap_foot': 'left',
                      'leading_foot': np.array(['right', 'left']),
                      'end_idx': np.array([50, 90]),
                      'left_xyz': np.column_stack([np.zeros(n), y, np.zeros(n)]),
                      'right_xyz': np.column_stack([np.zeros(n), y, np.zeros(n)])},
        }
        imu.draw_forward_distance(ax_dist, data, expected_m=5.0)
        self.assertEqual(ax_dist.get_ylabel(), 'forward Y [m]')
        n_without_ms = len(ax_dist.lines)
        self.assertGreaterEqual(n_without_ms, 4)
        # Landing circles should be small (~2.3 pt, half original radius)
        circle_sizes = [ln.get_markersize() for ln in ax_dist.lines if ln.get_marker() == 'o']
        self.assertTrue(circle_sizes and all(s <= 2.5 for s in circle_sizes))

        # Passing optional midstance_steps overlays opposite-foot peak-swing squares
        ax_dist.clear()
        ms = {'peak_idx': np.array([30.0, 70.0]), 'peak_side': np.array(['right', 'left'])}
        imu.draw_forward_distance(ax_dist, data, expected_m=5.0, midstance_steps=ms)
        sq_lines = [ln for ln in ax_dist.lines if ln.get_marker() == 's']
        self.assertEqual(len(sq_lines), 2)
        plt.close(fig)


if __name__ == '__main__':
    unittest.main()
