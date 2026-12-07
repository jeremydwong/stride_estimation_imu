"""Batch 3 item #5: early Stop press / forward swing chaining tests."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import brock_functions as bf
import stride_imu.inertial as inertial


def _build_synthetic_walk(n, swings, period=0.01, quiet_spans=()):
    """Build synthetic raw feet + precomputed FootTrajectory arrays.

    swings: list of (side, s0, s1, peak_vm, x_end) where `side` is 'left' or
        'right', `[s0, s1)` is the swing interval (samples), `peak_vm` is peak
        foot speed (m/s), and `x_end` is that foot's +x position upon landing.
    quiet_spans: optional list of (a, b) intervals forced raw-still on both feet.
    """
    vm = {'left': np.zeros(n), 'right': np.zeros(n)}
    w_mag = {'left': np.zeros(n), 'right': np.zeros(n)}
    pos = {'left': np.zeros((n, 3)), 'right': np.zeros((n, 3))}
    stat = {'left': np.ones(n, bool), 'right': np.ones(n, bool)}
    ffw = {'left': np.zeros(n, bool), 'right': np.zeros(n, bool)}

    cur_x = {'left': 0.0, 'right': 0.0}
    last_t = {'left': 0, 'right': 0}

    for side, s0, s1, peak_vm, x_end in swings:
        # Hold previous position until swing starts
        pos[side][last_t[side]:s0, 0] = cur_x[side]
        # Triangular speed profile that settles to 0 at s1 - 1
        length = s1 - s0
        mid = length // 2
        up = np.linspace(0.2, peak_vm, max(mid, 1), endpoint=False)
        down = np.linspace(peak_vm, 0.0, length - len(up))
        vm[side][s0:s1] = np.r_[up, down]
        # Raw gyro moving (> STILL_RAD_S) across the swing
        w_mag[side][s0:s1 - 1] = 3.0
        # Position advances linearly across the swing
        pos[side][s0:s1, 0] = np.linspace(cur_x[side], x_end, length)
        stat[side][s0:s1 - 1] = False
        # Footfall recorded at landing
        if s1 - 1 < n:
            ffw[side][s1 - 1] = True
        cur_x[side] = x_end
        last_t[side] = s1

    for side in ('left', 'right'):
        pos[side][last_t[side]:, 0] = cur_x[side]
        # Opening stance footfall if standing at start
        if swings:
            first_s0 = min(s0 for _, s0, _, _, _ in swings)
            if first_s0 > 10:
                ffw[side][first_s0 - 5] = True

    for a, b in quiet_spans:
        for side in ('left', 'right'):
            w_mag[side][a:b] = 0.0

    # Store global sample index in Ab[:, 0] so the fake engine knows the slice
    idx_col = np.arange(n, dtype=float)
    feet = {}
    for side in ('left', 'right'):
        wb = np.c_[w_mag[side] * period, np.zeros(n), np.zeros(n)]
        ab = np.c_[idx_col, np.zeros(n), np.full(n, 9.81)]
        feet[('s1', side)] = NS(Wb=wb, Ab=ab)

    def fake_engine(WbL, AbL, WbR, AbR, p, **kwargs):
        a = int(round(AbL[0, 0]))
        b = a + len(AbL)
        out = []
        for side in ('left', 'right'):
            out.append(NS(
                Vm=vm[side][a:b].copy(),
                P=pos[side][a:b].copy(),
                FF_walking=ffw[side][a:b].copy(),
                stationary_periods=stat[side][a:b].copy(),
                euler=np.zeros((b - a, 3)),
            ))
        return tuple(out)

    return feet, fake_engine


class Batch3EarlyStopConfigTests(unittest.TestCase):
    def test_module_defaults(self):
        self.assertEqual(bf.STOP_EXTEND_MAX_S, 5.0)
        self.assertIs(bf.CHAIN_FORWARD, True)


class ContinuesWalkingAfterTests(unittest.TestCase):
    def _make_feet(self, left_w, right_w, period=0.01):
        mk = lambda w: NS(Wb=np.c_[np.asarray(w, float) * period,
                                   np.zeros(len(w)), np.zeros(len(w))])
        return {('s1', 'left'): mk(left_w), ('s1', 'right'): mk(right_w)}

    def test_committed_swing_within_gap_no_pause_returns_true(self):
        p = 0.01
        # end_abs=100, swing at 105 (0.05 s gap, no pause)
        feet = self._make_feet([3.0] * 250, [3.0] * 250, p)
        eL = NS(Vm=np.r_[np.zeros(105), np.full(30, 2.5), np.zeros(115)])
        eR = NS(Vm=np.zeros(250))
        self.assertTrue(
            bf._continues_walking_after(feet, 's1', eL, eR, 0, 100, p)
        )

    def test_handoff_pause_blocks_chaining(self):
        p = 0.01
        # end_abs=100; both feet still 107..145 (0.38 s >= 0.25 s); swing at 150 (0.50 s)
        w = [0.0] * 150 + [3.0] * 50
        feet = self._make_feet(w, w, p)
        eL = NS(Vm=np.r_[np.zeros(150), np.full(30, 2.0), np.zeros(20)])
        eR = NS(Vm=np.zeros(200))
        self.assertFalse(
            bf._continues_walking_after(feet, 's1', eL, eR, 0, 100, p)
        )

    def test_no_swing_within_chain_gap_returns_false(self):
        p = 0.01
        # swing starts at 170 (0.70 s > CHAIN_GAP_S=0.6 s after end_abs=100)
        feet = self._make_feet([3.0] * 250, [3.0] * 250, p)
        eL = NS(Vm=np.r_[np.zeros(170), np.full(30, 2.0), np.zeros(50)])
        eR = NS(Vm=np.zeros(250))
        self.assertFalse(
            bf._continues_walking_after(feet, 's1', eL, eR, 0, 100, p)
        )

    def test_subthreshold_shuffle_does_not_chain(self):
        p = 0.01
        # peak 0.5 m/s < DEFAULT_START_FOOTSPEED_HIGH (0.9 m/s)
        feet = self._make_feet([3.0] * 250, [3.0] * 250, p)
        eL = NS(Vm=np.r_[np.zeros(105), np.full(30, 0.5), np.zeros(115)])
        eR = NS(Vm=np.zeros(250))
        self.assertFalse(
            bf._continues_walking_after(feet, 's1', eL, eR, 0, 100, p)
        )

    def test_reads_start_footspeed_high_at_call_time(self):
        p = 0.01
        feet = self._make_feet([3.0] * 250, [3.0] * 250, p)
        eL = NS(Vm=np.r_[np.zeros(105), np.full(30, 1.2), np.zeros(115)])
        eR = NS(Vm=np.zeros(250))
        with patch.object(inertial, 'DEFAULT_START_FOOTSPEED_HIGH', 1.5):
            self.assertFalse(
                bf._continues_walking_after(feet, 's1', eL, eR, 0, 100, p)
            )


class ForwardSwingChainingWindowTests(unittest.TestCase):
    def _t10_like_walk(self):
        """Simulate s07_s08 T10 r1 b1: Stop pressed 3.18 s early.

        Swings run continuously up to sample 595 (real stop). Stop is pressed
        at i1=277. At k=2 (+2 s, stop=477, end=464), stop_after() already sees
        the real stop at 595 (+1.31 s <= 1.5 s), while 3 committed swings sit
        between 470 and 595 with 0.05 s gaps.
        """
        swings = [
            ('left',  110, 150, 3.5, 0.8),
            ('right', 155, 195, 3.6, 1.6),
            ('left',  200, 240, 3.8, 2.4),
            ('right', 245, 285, 3.8, 3.2),
            ('left',  290, 330, 3.9, 4.0),
            ('right', 335, 375, 4.0, 4.8),
            ('left',  380, 420, 4.0, 5.6),
            ('right', 425, 465, 4.0, 6.4),
            # 3 swings after k=2's snugged end (~464), before real stop at 595:
            ('left',  470, 510, 4.0, 7.2),
            ('right', 515, 555, 3.2, 8.0),
            ('left',  560, 595, 1.4, 8.5),
        ]
        return _build_synthetic_walk(1200, swings, period=0.01)

    def test_early_stop_chains_past_k2_to_true_stop(self):
        feet, engine = self._t10_like_walk()
        with patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(feet, 's1', 100, 277, 0.01)

        self.assertTrue(win['stop_found'])
        # Must extend past +2 s (k=2) to capture all 3 remaining swings up to 594
        self.assertGreater(win['end_extended_s'], 2.0)
        self.assertGreaterEqual(win['end'], 590)
        self.assertLessEqual(win['end'], 596)
        self.assertFalse(win['walkback_cut'])
        # Internal helper key must not leak
        self.assertNotIn('continues_after', win)
        self.assertNotIn('_infos', win)

    def test_chain_forward_false_restores_legacy_behavior(self):
        feet, engine = self._t10_like_walk()
        with patch.object(bf, 'CHAIN_FORWARD', False), \
             patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(feet, 's1', 100, 277, 0.01)

        # Legacy stops at k=2 (+2 s) as soon as stop_after sees the stop 1.3 s ahead
        self.assertTrue(win['stop_found'])
        self.assertAlmostEqual(win['end_extended_s'], 2.0, places=6)
        self.assertLess(win['end'], 475)

    def test_handoff_pause_does_not_chain_into_turn_step(self):
        """Simulate T41 r2 b1: gait ends at ~349, 0.38 s both-feet-still pause
        (355..393 >= STOP_HOLD_S=0.25 s), then turn step at 400 (0.50 s gap)."""
        swings = [
            ('left',  110, 150, 3.0, 0.8),
            ('right', 155, 195, 3.2, 1.6),
            ('left',  200, 240, 3.2, 2.4),
            ('right', 245, 285, 3.2, 3.2),
            ('left',  290, 330, 2.8, 4.0),
            ('right', 332, 350, 1.5, 4.4),
            # 0.50 s later (after a 0.38 s both-feet-still pause), a turn step starts:
            ('left',  400, 440, 2.5, 4.2),
            ('right', 445, 485, 2.5, 3.5),
        ]
        feet, engine = _build_synthetic_walk(
            900, swings, period=0.01, quiet_spans=[(350, 398)]
        )
        with patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(feet, 's1', 100, 360, 0.01)

        self.assertTrue(win['stop_found'])
        self.assertAlmostEqual(win['end_extended_s'], 0.0, places=6)
        self.assertLessEqual(win['end'], 355)

    def test_extension_reaching_walkback_is_cut_by_walkback_cut(self):
        """Extending past early Stop into an immediate reversal triggers WALKBACK_CUT."""
        swings = [
            ('left',  110, 150, 3.5, 1.0),
            ('right', 155, 195, 3.5, 2.0),
            ('left',  200, 240, 3.5, 3.0),
            ('right', 245, 285, 3.5, 4.0),
            ('left',  290, 330, 3.5, 5.0),
            ('right', 335, 375, 3.5, 6.0),   # farthest forward (turn)
            # Immediate reversal with no pause:
            ('left',  380, 420, 3.5, 4.8),
            ('right', 425, 465, 3.5, 3.6),
            ('left',  470, 510, 3.5, 2.4),
            ('right', 515, 555, 3.5, 1.2),
        ]
        feet, engine = _build_synthetic_walk(1000, swings, period=0.01)
        with patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(feet, 's1', 100, 277, 0.01)

        self.assertTrue(win['walkback_cut'])
        self.assertGreaterEqual(win['walkback_steps'], bf.WALKBACK_MIN_BACK_STEPS)
        # Cut stays near the turn (~374), not out in the walk-back (555)
        self.assertLessEqual(win['end'], 420)

    def test_manual_window_never_extends_when_swings_continue(self):
        feet, engine = self._t10_like_walk()
        with patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(
                feet, 's1', 100, 277, 0.01, manual=True
            )

        self.assertAlmostEqual(win['end_extended_s'], 0.0, places=6)
        self.assertLess(win['end'], 277)
        self.assertFalse(win['stop_found'])

    def test_last_stop_w_fallback_when_continues_until_max_extend(self):
        """If stop_found was True at some k, but continues_after stayed True
        until +STOP_EXTEND_MAX_S, keep last_stop_w instead of reverting to first."""
        # Walk continues steadily past +5 s (i1=200 -> max stop=700), with a
        # real stop at 800 (+1.0 s past k=5's end ~695 -> stop_found=True at k=5,
        # while a swing at 700..740 keeps continues_after=True at k=5).
        swings = []
        x = 0.0
        for idx, s0 in enumerate(range(110, 770, 45)):
            side = 'left' if idx % 2 == 0 else 'right'
            x += 0.8
            swings.append((side, s0, s0 + 40, 3.5, x))
        feet, engine = _build_synthetic_walk(1200, swings, period=0.01)
        with patch.object(bf.imu, 'compute_position_two_imus', side_effect=engine):
            win = bf.find_straight_gait_window(feet, 's1', 100, 200, 0.01)

        self.assertTrue(win['stop_found'])
        self.assertGreater(win['end_extended_s'], 0.0)
        self.assertGreater(win['end'], 650)
        self.assertNotIn('continues_after', win)


if __name__ == '__main__':
    unittest.main()
