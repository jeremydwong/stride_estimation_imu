"""Unit tests for Batch 1 items (#6, #15, #8, #12, #13, #3)."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

import brock_functions as bf
import stride_imu as imu


def _fake_compute_position(wb, ab, period):
    n = len(wb)
    return NS(Vm=np.zeros(n), P=np.zeros((n, 3)))


def _make_fake_feet(n=4000, period=0.01):
    """Minimal synthetic foot recordings (all stationary)."""
    wb = np.zeros((n, 3))
    ab = np.tile([0.0, 0.0, 9.81], (n, 1))
    rec = lambda: NS(Wb=wb.copy(), Ab=ab.copy(), period=period, file_path='',
                     __len__=lambda self=None: n)
    class FakeRec:
        def __init__(self):
            self.Wb = wb.copy()
            self.Ab = ab.copy()
            self.period = period
            self.file_path = ''
        def __len__(self):
            return n
    return {lab: FakeRec() for lab in (
        'left_foot_a', 'right_foot_a', 'left_foot_b', 'right_foot_b')}


def _make_fake_bout_res(t0_abs=1200, end_abs=1600, j0=1100, period=0.01,
                        start_from='snug', angle_deg=35.0):
    """Build a synthetic bout_sync_strides_steps() dict with rotated tracks."""
    j1 = end_abs + 1
    n = j1 - j0
    t_ref = t0_abs - j0
    t = (np.arange(n) - t_ref) * period

    # Straight walk along heading `angle_deg` from +Y, starting at t_ref
    # Left foot travels 5.0 m, right foot travels 5.2 m (walked_m = 5.1 m)
    theta = np.deg2rad(angle_deg)
    u = np.array([np.sin(theta), np.cos(theta)])  # unit direction in (lat, fwd)
    perp = np.array([u[1], -u[0]])

    prog = np.clip((np.arange(n) - t_ref) / float(end_abs - t0_abs), 0.0, 1.0)
    origin_l = np.array([1.2, -0.4])
    origin_r = np.array([1.4, -0.3])
    left_xy = origin_l + np.outer(prog * 5.0, u) - np.outer(np.full(n, 0.1), perp)
    right_xy = origin_r + np.outer(prog * 5.2, u) + np.outer(np.full(n, 0.1), perp)
    # Add pre-snug stance drift before t_ref to confirm zeroing at gi = t_ref
    left_xy[:t_ref] += np.array([0.25, -0.15])
    right_xy[:t_ref] += np.array([-0.20, 0.10])

    left_xyz = np.column_stack([left_xy, np.zeros(n)])
    right_xyz = np.column_stack([right_xy, np.zeros(n)])

    l_vm = np.where(np.arange(n) >= t_ref, 1.2 + 0.3 * np.sin(prog * 4 * np.pi), 0.05)
    r_vm = np.where(np.arange(n) >= t_ref, 1.0 + 0.3 * np.cos(prog * 4 * np.pi), 0.05)
    am = np.full(n, 9.81)

    l_ff = np.array([t_ref, t_ref + 100, t_ref + 250, n - 1], dtype=int)
    r_ff = np.array([t_ref, t_ref + 50, t_ref + 180, n - 1], dtype=int)

    start_idx = np.array([t_ref, t_ref + 50, t_ref + 100, t_ref + 180], dtype=int)
    end_idx = np.array([t_ref + 50, t_ref + 100, t_ref + 180, t_ref + 250], dtype=int)
    leading = np.array(['right', 'left', 'right', 'left'])
    step_time = (end_idx - start_idx) * period
    step_speed = np.array([0.85, 1.25, 1.30, 1.15])
    step_len = np.array([0.45, 0.65, 0.72, 0.68])
    step_wid = np.array([0.20, 0.14, 0.15, 0.13])

    steps = {
        'leading_foot': leading,
        'start_idx': start_idx,
        'end_idx': end_idx,
        'time': step_time,
        'frwd_speed': step_speed,
        'length': step_len,
        'width': step_wid,
        'left_xyz': left_xyz,
        'right_xyz': right_xyz,
        'anchor': (t_ref, t_ref),
        'anchor_drift_seconds': 0.0,
        'n_same_foot_skips': 0,
        'n_too_slow': 0,
        'start_snap': t_ref if start_from != 'onset' else None,
        'start_snap_foot': 'right' if start_from != 'onset' else None,
        'start_high': 0.9,
        'start_low': 0.25,
        'end_snap': n - 1,
        'end_snap_foot': 'left',
    }
    sides = {
        'left': {'Vm': l_vm, 'Am': am, 'ff_idx': l_ff,
                 'ff_t': (l_ff - t_ref) * period, 'ff_v': l_vm[l_ff]},
        'right': {'Vm': r_vm, 'Am': am, 'ff_idx': r_ff,
                  'ff_t': (r_ff - t_ref) * period, 'ff_v': r_vm[r_ff]},
    }
    step_sides = {
        'left': {'t': (end_idx[leading == 'left'] - t_ref) * period,
                 'v': l_vm[end_idx[leading == 'left']]},
        'right': {'t': (end_idx[leading == 'right'] - t_ref) * period,
                  'v': r_vm[end_idx[leading == 'right']]},
    }
    win = {
        'snip': j0, 'onset': t0_abs, 'start': t0_abs, 'end': end_abs,
        'start_from': start_from, 'end_foot': 'left', 'stop_found': True,
        'end_extended_s': 0.0, 'stop_searched_s': 0.0,
        'walkback_cut': False, 'walkback_steps': 0, 'chain_back_s': 0.0,
    }
    return {
        'subject': 's1', 'period': period, 'onset': t0_abs,
        't_ref': t_ref, 't0_abs': t0_abs, 'end_abs': end_abs,
        'slice': (j0, j1), 't': t,
        'sides': sides, 'step_sides': step_sides, 'steps': steps,
        'n_steps': len(step_time), 'initial_separation': 0.2,
        'left_info': NS(P=left_xyz, Vm=l_vm),
        'right_info': NS(P=right_xyz, Vm=r_vm),
        'window': win,
        'stop_found': True, 'end_extended_s': 0.0, 'stop_searched_s': 0.0,
        'walkback_cut': False, 'walkback_steps': 0, 'chain_back_s': 0.0,
    }


# ---------------------------------------------------------------------------
# Item #6: Package size & hand-off pose in tables and SVGs
# ---------------------------------------------------------------------------
class PackagePoseTests(unittest.TestCase):
    def test_load_condition_table_and_expected_bouts_carry_pose(self):
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / 'trialtable.csv'
            pd.DataFrame({
                'Trial #': [1, 2],
                'rand #': [5, 12],
                'Distance (m)': [12.0, 2.5],
                'Package size': [' Large ', 'Ring'],
                'Hand-off pose': [' Waist ', np.nan],
                'Rep1 status': ['ok', ''],
                'Rep2 status': ['', 'note'],
            }).to_csv(csv, index=False)
            cond = bf.load_condition_table(str(csv))
        self.assertEqual(cond['package'].tolist(), ['large', 'ring'])
        self.assertEqual(cond['pose'].tolist(), ['waist', ''])

        exp = bf.expected_bouts(cond, reps=2, walkers_per_rep=2)
        self.assertIn('pose', exp.columns)
        self.assertEqual(exp.loc[exp['trial'] == 1, 'pose'].tolist(), ['waist'] * 4)
        self.assertEqual(exp.loc[exp['trial'] == 2, 'pose'].tolist(), [''] * 4)

    def test_inspect_figure_suptitle_includes_distance_package_pose_and_handles_legacy(self):
        feet = _make_fake_feet()
        res = _make_fake_bout_res()
        aligned = pd.DataFrame(dict(
            trial=[10], rep=[1], bout=[1], distance_m=[12.0],
            package=['large'], pose=['waist'],
            start_s=[11.5], stop_s=[16.5], walker=['left_foot_a'],
            align_max_m=[12.1], snip=[0.0], inferred=[False],
        ))
        with patch.object(bf, 'bout_sync_strides_steps', return_value=res), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            fig, _ = bf._build_inspect_figure(
                feet, aligned, trial=10, rep=1, session_tag='s07_s08',
                neighbor_s=5.0)
            suptitle = fig._suptitle.get_text()
            plt.close(fig)
        self.assertEqual(
            suptitle,
            's07_s08 trial 10 rep 1 \u2014 12 m \u00b7 package: large \u00b7 pose: waist')

        # Older cached CSV without pose or package still works gracefully
        legacy = aligned.drop(columns=['pose', 'package'])
        with patch.object(bf, 'bout_sync_strides_steps', return_value=res), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            fig2, _ = bf._build_inspect_figure(
                feet, legacy, trial=10, rep=1, session_tag='s07_s08',
                neighbor_s=5.0)
            suptitle2 = fig2._suptitle.get_text()
            plt.close(fig2)
        self.assertEqual(suptitle2, 's07_s08 trial 10 rep 1 \u2014 12 m')

    def test_manual_correct_suptitle_includes_package_and_pose(self):
        feet = _make_fake_feet()
        aligned = pd.DataFrame(dict(
            trial=[10, 10], rep=[1, 1], bout=[1, 2], distance_m=[12.0, 12.0],
            package=['large', 'large'], pose=['waist', 'waist'],
            start_s=[10.0, 20.0], stop_s=[15.0, 25.0],
            walker=['left_foot_a', 'left_foot_b'],
        ))
        with patch.object(bf, 'ensure_interactive_backend', return_value='notebook'), \
             patch.object(bf, '_display_interactive_figure'), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            ctrls = bf.manual_correct(
                feet, aligned, [(10, 1)], session_tag='s07_s08', neighbor_s=2.0)
            sup = ctrls[0].fig._suptitle.get_text()
            plt.close(ctrls[0].fig)
        self.assertIn('target 12 m \u00b7 package: large \u00b7 pose: waist', sup)

        # Legacy table without pose/package
        legacy = aligned.drop(columns=['pose', 'package'])
        with patch.object(bf, 'ensure_interactive_backend', return_value='notebook'), \
             patch.object(bf, '_display_interactive_figure'), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            ctrls2 = bf.manual_correct(
                feet, legacy, [(10, 1)], session_tag='s07_s08', neighbor_s=2.0)
            sup2 = ctrls2[0].fig._suptitle.get_text()
            plt.close(ctrls2[0].fig)
        self.assertIn('(target 12 m)', sup2)


# ---------------------------------------------------------------------------
# Item #15: subject_ids_from_xlsx, session/imu_person/participant_id, _bout_title
# ---------------------------------------------------------------------------
class ParticipantMetadataTests(unittest.TestCase):
    def test_subject_ids_from_xlsx_parses_and_strips_ab_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            xlsx = Path(d) / 'SubInfo2.xlsx'
            wb = openpyxl.Workbook()
            ws1 = wb.active
            ws1.title = 's01_s02'
            ws1['B2'] = 'Subject ID'
            ws1['C2'] = ' s01A '
            ws1['D2'] = 's02B'

            ws2 = wb.create_sheet('s07_s08')
            ws2['B2'] = 'Subject ID'
            ws2['C2'] = 's07'
            ws2['D2'] = ' s08'

            ws3 = wb.create_sheet('bad_sheet')
            ws3['B2'] = 'Other'

            ws4 = wb.create_sheet('incomplete_sheet')
            ws4['B2'] = 'Subject ID'
            ws4['C2'] = 's09'
            wb.save(xlsx)

            self.assertEqual(bf.subject_ids_from_xlsx(str(xlsx), 's01_s02'),
                             {'a': 's01', 'b': 's02'})
            self.assertEqual(bf.subject_ids_from_xlsx(str(xlsx), 's07_s08'),
                             {'a': 's07', 'b': 's08'})
            with self.assertRaises(ValueError):
                bf.subject_ids_from_xlsx(str(xlsx), 'bad_sheet')
            with self.assertRaises(ValueError):
                bf.subject_ids_from_xlsx(str(xlsx), 'incomplete_sheet')

    def test_assign_walkers_populates_metadata_on_all_rows_including_missed(self):
        measured = pd.DataFrame({
            'dist_left_foot_a': [2.3, 3.3, 0.2, 2.4],
            'dist_right_foot_a': [2.1, 0.9, 0.1, 2.2],
            'dist_left_foot_b': [0.1, 1.4, 2.6, 0.3],
            'dist_right_foot_b': [0.2, 1.8, 2.4, 0.1],
        })
        aligned = pd.DataFrame(dict(
            trial=[13, 13, 13, 13, 14, 14],
            rep=[1, 1, 2, 2, 1, 2],
            bout=[1, 2, 1, 2, 2, 1],
            distance_m=[2.5] * 6,
            snip=[0., 1., 2., 3., np.nan, np.nan],
            align_max_m=[2.3, 3.3, 2.6, 2.4, np.nan, np.nan],
            walker=['left_foot_a', 'left_foot_a', 'left_foot_b',
                    'left_foot_a', '', ''],
        ))
        result = {'measured': measured, 'aligned': aligned,
                  'missed': aligned.iloc[[4, 5]]}
        with patch.object(bf, 'estimate_reaction_s', return_value=np.zeros(6)), \
             patch.object(bf, 'flag_jumped_gun', return_value=np.zeros(6, bool)):
            # Auto-derived from session_tag
            out = bf.assign_walkers_by_protocol(
                {}, result, first_walker='a', session_tag='s07_s08')
            df = out['aligned']
            self.assertEqual(df['session'].tolist(), ['s07_s08'] * 6)
            self.assertEqual(df['imu_person'].tolist(),
                             ['A', 'B', 'B', 'A', 'B', 'B'])
            self.assertEqual(df['participant_id'].tolist(),
                             ['s07', 's08', 's08', 's07', 's08', 's08'])
            # Missed rows keep walker='' but still have imu_person & participant_id
            self.assertEqual(out['missed']['walker'].tolist(), ['', ''])
            self.assertEqual(out['missed']['participant_id'].tolist(), ['s08', 's08'])
            self.assertEqual(out['missed']['imu_person'].tolist(), ['B', 'B'])

            # Explicit subject_ids overrides session_tag (e.g. swapped sensors)
            out_swap = bf.assign_walkers_by_protocol(
                {}, result, first_walker='a',
                subject_ids={'a': 's08', 'b': 's07'}, session_tag='s07_s08')
            self.assertEqual(out_swap['aligned']['participant_id'].tolist(),
                             ['s08', 's07', 's07', 's08', 's07', 's07'])

            # Backward compatibility when omitted
            out_legacy = bf.assign_walkers_by_protocol({}, result)
            self.assertEqual(out_legacy['aligned']['session'].tolist(), [''] * 6)
            self.assertEqual(out_legacy['aligned']['participant_id'].tolist(), [''] * 6)
            self.assertEqual(out_legacy['aligned']['imu_person'].tolist(),
                             ['A', 'B', 'B', 'A', 'B', 'B'])

    def test_bout_title_includes_participant_id_when_present(self):
        row = pd.Series(dict(rep=1, bout=1, walker='right_foot_a',
                             distance_m=12.0, align_max_m=12.3,
                             participant_id='s07', imu_person='A'))
        title = bf._bout_title(row, walked_m=11.9)
        self.assertIn('s07 (A)', title)
        self.assertIn('right_foot_a walks', title)
        self.assertIn('walked 11.9 m', title)

        # Legacy row without participant_id
        row_old = pd.Series(dict(rep=1, bout=1, walker='right_foot_a',
                                 distance_m=12.0))
        title_old = bf._bout_title(row_old)
        self.assertTrue(title_old.startswith('rep 1 bout 1: right_foot_a walks'))


# ---------------------------------------------------------------------------
# Item #3: Explicit start-snug labeling in SVG figures
# ---------------------------------------------------------------------------
class StartSnugLabelTests(unittest.TestCase):
    def _render(self, start_from):
        feet = _make_fake_feet()
        pairs = bf.feet_pairs_from_labels(feet)
        res = _make_fake_bout_res(start_from=start_from)
        row = pd.Series(dict(trial=5, rep=1, bout=1, distance_m=5.0,
                             start_s=11.5, stop_s=16.5, walker='left_foot_a',
                             align_max_m=5.1, manual=(start_from == 'pinned')))
        fig = plt.figure(figsize=(10, 5))
        gs = fig.add_gridspec(1, 1)
        axes5 = imu.make_bout_axes(fig, gs[0])
        with patch.object(bf, 'bout_sync_strides_steps', return_value=res), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            bf._render_inspect_block(
                axes5, feet, pairs, row, period=0.01,
                resnug=(start_from != 'pinned'))
        texts = [t.get_text() for t in axes5[2].texts]
        plt.close(fig)
        return texts

    def test_snug_start_annotation_and_status_text(self):
        texts = self._render('snug')
        self.assertIn('Snug start', texts)
        self.assertIn('Snug end', texts)
        status = [t for t in texts if 'gait duration' in t]
        self.assertEqual(len(status), 1)
        self.assertIn('start snugged (reaction', status[0])

    def test_pinned_and_onset_start_labels(self):
        texts_pinned = self._render('pinned')
        self.assertIn('Manual start', texts_pinned)
        self.assertTrue(any('manual start' in t for t in texts_pinned))

        texts_onset = self._render('onset')
        self.assertIn('Walk onset', texts_onset)
        self.assertTrue(any('walk onset' in t for t in texts_onset))


# ---------------------------------------------------------------------------
# Items #12 & #13: Overview gait shading + bold white-boxed labels + neighbors
# ---------------------------------------------------------------------------
class OverviewShadingAndLabelTests(unittest.TestCase):
    def test_shade_overview_bout_analyzed_plus_raw_diff_and_style(self):
        fig, ax = plt.subplots()
        row = pd.Series(dict(trial=1, rep=2, bout=2, walker='right_foot_a'))
        # Raw button press [100, 114.65], analyzed walkback-cut gait [100.16, 104.59]
        arts = bf._shade_overview_bout(
            ax, row, start_s=100.0, stop_s=114.65,
            gait_start_s=100.16, gait_end_s=104.59)
        # 2 spans (raw + gait), 4 vlines (2 dashed raw + 2 solid gait), 1 text = 7 artists
        self.assertEqual(len(arts), 7)
        self.assertEqual(len(ax.patches), 2)
        self.assertEqual(len(ax.lines), 4)
        self.assertEqual(len(ax.texts), 1)

        txt = ax.texts[0]
        self.assertEqual(txt.get_text(), 'T1 r2 b2 (A)')
        self.assertEqual(txt.get_fontweight(), 'bold')
        self.assertGreaterEqual(txt.get_zorder(), 6)
        bbox = txt.get_bbox_patch()
        self.assertIsNotNone(bbox)
        self.assertEqual(bbox.get_facecolor()[:3], (1.0, 1.0, 1.0))

        # Active bout highlight colors must contrast with black/green traces
        for person in ('a', 'b'):
            self.assertNotEqual(bf.OVERVIEW_BOUT_COLOR[person],
                                bf.OVERVIEW_COLOR[person])

        # Removing every returned artist leaves the axes completely clean
        for a in arts:
            a.remove()
        self.assertEqual(len(ax.patches), 0)
        self.assertEqual(len(ax.lines), 0)
        self.assertEqual(len(ax.texts), 0)
        plt.close(fig)

    def test_shade_overview_bout_no_raw_overlay_when_close(self):
        fig, ax = plt.subplots()
        row = pd.Series(dict(trial=5, rep=1, bout=1, walker='left_foot_b'))
        arts = bf._shade_overview_bout(
            ax, row, start_s=50.0, stop_s=55.0,
            gait_start_s=50.2, gait_end_s=54.8)
        # 1 span + 2 solid vlines + 1 text = 4 artists
        self.assertEqual(len(arts), 4)
        self.assertEqual(len(ax.patches), 1)
        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(ax.texts[0].get_text(), 'T5 r1 b1 (B)')
        plt.close(fig)

    def test_neighbor_bouts_prefers_gait_bounds_with_fallback(self):
        aligned = pd.DataFrame(dict(
            trial=[1, 2, 3], rep=[1, 1, 1], bout=[1, 1, 1],
            walker=['left_foot_a', 'right_foot_b', 'left_foot_a'],
            start_s=[10.0, 20.0, 35.0], stop_s=[25.0, 26.0, 42.0],
            gait_start_s=[10.5, np.nan, 35.2], gait_end_s=[15.0, np.nan, 40.0],
        ))
        nbs = bf._neighbor_bouts(aligned, trial=2, rep=1, lo=0.0, hi=50.0)
        self.assertEqual(len(nbs), 2)
        self.assertEqual(nbs[0][:3], ('T1 b1 (A)', 10.5, 15.0))
        self.assertEqual(nbs[1][:3], ('T3 b1 (A)', 35.2, 40.0))

        # When gait_start_s/gait_end_s are NaN, falls back to raw start_s/stop_s
        nbs_fb = bf._neighbor_bouts(aligned, trial=1, rep=1, lo=0.0, hi=50.0)
        self.assertEqual(nbs_fb[0][:3], ('T2 b1 (B)', 20.0, 26.0))

        # Without gait columns at all
        nbs_old = bf._neighbor_bouts(
            aligned.drop(columns=['gait_start_s', 'gait_end_s']),
            trial=2, rep=1, lo=0.0, hi=50.0)
        self.assertEqual(nbs_old[0][:3], ('T1 b1 (A)', 10.0, 25.0))

    def test_build_inspect_figure_passes_gait_bounds_to_overview_shade(self):
        feet = _make_fake_feet()
        # Raw press [10.0, 20.0] s; analyzed gait [12.0, 16.0] s
        res = _make_fake_bout_res(t0_abs=1200, end_abs=1600, j0=1100, period=0.01)
        aligned = pd.DataFrame(dict(
            trial=[1], rep=[2], bout=[2], distance_m=[5.0],
            package=['small'], pose=['ground'],
            start_s=[10.0], stop_s=[20.0], walker=['right_foot_a'],
            align_max_m=[5.5], snip=[0.0], inferred=[False],
        ))
        with patch.object(bf, 'bout_sync_strides_steps', return_value=res), \
             patch.object(imu, 'compute_position', side_effect=_fake_compute_position):
            fig, blocks = bf._build_inspect_figure(
                feet, aligned, trial=1, rep=2, session_tag='s05_s06',
                neighbor_s=5.0)
            shade = blocks[0]['shade']
            # Both raw dashed overlay and solid gait band must be present
            self.assertEqual(len(shade), 7)
            txt = [a for a in shade if hasattr(a, 'get_text')][0]
            self.assertEqual(txt.get_text(), 'T1 r2 b2 (A)')
            self.assertAlmostEqual(txt.get_position()[0], 12.0)

            # _DraggableTrial._shade_overview removes all old artists and redraws
            ctrl = bf._DraggableTrial(
                fig, feet, bf.feet_pairs_from_labels(feet), 0.01, blocks,
                5.0, (60.0, 4.5, 1.75), 0.2, 'firstonly', trial=1,
                out_csv='unused.csv', session_tag='s05_s06')
            blocks[0]['res'] = _make_fake_bout_res(
                t0_abs=1300, end_abs=1700, j0=1200, period=0.01)
            ctrl._shade_overview(blocks[0])
            txt2 = [a for a in blocks[0]['shade'] if hasattr(a, 'get_text')][0]
            self.assertAlmostEqual(txt2.get_position()[0], 13.0)
            self.assertEqual(len(blocks[0]['ov_ax'].texts), 1)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Item #8: Export step velocity & fore-aft displacement trajectory tables
# ---------------------------------------------------------------------------
class StepAndTrajectoryExportTests(unittest.TestCase):
    def test_export_steps_and_trajectories_csv_gz_and_csv(self):
        feet = _make_fake_feet()
        res = _make_fake_bout_res(t0_abs=1200, end_abs=1600, j0=1100, period=0.01,
                                  angle_deg=35.0)
        res['midstance_steps'] = {
            'stance_foot': np.array(['right', 'left', 'right']),
            'swing_foot': np.array(['left', 'right', 'left']),
            'start_idx': np.array([150.0, 230.0, 320.0]),
            'end_idx': np.array([230.0, 320.0, 410.0]),
            'time': np.array([0.80, 0.90, 0.90]),
            'frwd_speed': np.array([1.10, 1.32, 1.24]),
            'peak_idx': np.array([150.0, 230.0, 320.0, 410.0]),
            'peak_side': np.array(['right', 'left', 'right', 'left']),
            'n_same_foot_skips': 0,
        }
        expected_walked = imu.overhead_travel(res)['mean']
        aligned = pd.DataFrame(dict(
            session=['s07_s08', 's07_s08'],
            trial=[10, 10], rep=[1, 1], bout=[1, 2],
            participant_id=['s07', 's08'], imu_person=['A', 'B'],
            distance_m=[5.0, 5.0], package=['large', 'large'],
            pose=['waist', 'waist'], manual=[False, False],
            start_s=[11.5, np.nan], stop_s=[16.5, np.nan],
            walker=['left_foot_a', ''],
        ))
        with tempfile.TemporaryDirectory() as d, \
             patch.object(bf, 'bout_sync_strides_steps', return_value=res):
            out = bf.export_step_and_trajectory_tables(
                feet, aligned, d, 's07_s08')
            self.assertTrue(os.path.exists(out['steps_path']))
            self.assertTrue(os.path.exists(out['peak_opp_vel_steps_path']))
            self.assertTrue(os.path.exists(out['trajectories_path']))
            self.assertTrue(out['steps_path'].endswith('brock_s07_s08_steps.csv'))
            self.assertTrue(out['peak_opp_vel_steps_path'].endswith(
                'brock_s07_s08_steps_peak_opp_vel.csv'))
            self.assertTrue(
                out['trajectories_path'].endswith('brock_s07_s08_trajectories.csv'))

            # Reload from disk to verify serialization
            steps = pd.read_csv(out['steps_path'], keep_default_na=True)
            ms_steps = pd.read_csv(out['peak_opp_vel_steps_path'], keep_default_na=True)
            traj = pd.read_csv(out['trajectories_path'])

            expected_step_cols = [
                'session', 'trial', 'rep', 'bout', 'participant_id', 'imu_person',
                'distance_m', 'package', 'pose', 'manual',
                'step_num', 'leading_foot', 't_start_s', 't_end_s', 'step_time_s',
                'step_speed_mps', 'step_length_m', 'step_width_m', 'mid_fwd_m',
                'pct_time', 'pct_dist',
            ]
            expected_ms_cols = [
                'session', 'trial', 'rep', 'bout', 'participant_id', 'imu_person',
                'distance_m', 'package', 'pose', 'manual',
                'step_num', 'stance_foot', 'swing_foot', 't_start_s', 't_end_s',
                'step_time_s', 'step_speed_mps', 'mid_fwd_m', 'pct_time', 'pct_dist',
            ]
            expected_traj_cols = [
                'session', 'trial', 'rep', 'bout', 'participant_id', 'imu_person',
                'distance_m', 'package', 'pose', 'manual',
                't_s', 'left_fwd_m', 'right_fwd_m', 'mid_fwd_m',
                'left_lat_m', 'right_lat_m',
                'left_speed_mps', 'right_speed_mps', 'mid_speed_mps',
                'left_peak_opp_vel', 'right_peak_opp_vel',
            ]
            self.assertEqual(list(steps.columns), expected_step_cols)
            self.assertEqual(list(ms_steps.columns), expected_ms_cols)
            self.assertEqual(list(traj.columns), expected_traj_cols)

            # Mid-stance (peak opposite-foot velocity) steps: step 0 anchor + 3 steps
            self.assertEqual(len(ms_steps), 4)
            self.assertEqual(ms_steps['step_num'].tolist(), [0, 1, 2, 3])
            self.assertEqual(ms_steps.loc[0, 'step_speed_mps'], 0.0)
            np.testing.assert_allclose(
                ms_steps.loc[1:, 'step_speed_mps'].to_numpy(),
                [1.10, 1.32, 1.24])
            # Trajectory boolean event columns mark exact opposite-foot peak samples
            # t_ref = 100, peak_idx = [150(R), 230(L), 320(R), 410(L)] -> rel = [50, 130, 220, 310]
            self.assertEqual(
                np.where(traj['left_peak_opp_vel'].to_numpy())[0].tolist(),
                [50, 220])
            self.assertEqual(
                np.where(traj['right_peak_opp_vel'].to_numpy())[0].tolist(),
                [130, 310])

            # Missed bout 2 was skipped; bout 1 has step 0 + 4 steps = 5 rows
            self.assertEqual(len(steps), 5)
            self.assertEqual(steps['step_num'].tolist(), [0, 1, 2, 3, 4])
            self.assertEqual(steps.loc[0, 't_start_s'], 0.0)
            self.assertEqual(steps.loc[0, 't_end_s'], 0.0)
            self.assertEqual(steps.loc[0, 'step_speed_mps'], 0.0)
            self.assertEqual(steps.loc[0, 'mid_fwd_m'], 0.0)
            self.assertEqual(steps.loc[0, 'pct_time'], 0.0)
            self.assertEqual(steps.loc[0, 'pct_dist'], 0.0)
            self.assertTrue(pd.isna(steps.loc[0, 'step_width_m']))
            self.assertEqual(steps['participant_id'].unique().tolist(), ['s07'])
            self.assertEqual(steps['package'].unique().tolist(), ['large'])
            self.assertEqual(steps['pose'].unique().tolist(), ['waist'])
            np.testing.assert_allclose(
                steps.loc[1:, 'step_speed_mps'].to_numpy(),
                [0.85, 1.25, 1.30, 1.15])
            # Monotonically increasing progress percentages
            self.assertTrue((np.diff(steps['pct_time']) > 0).all())
            self.assertTrue((np.diff(steps['pct_dist']) > 0).all())

            # Continuous trajectories: clipped to t >= 0 (401 samples: 0..4.00 s)
            self.assertEqual(len(traj), 401)
            self.assertAlmostEqual(traj['t_s'].iloc[0], 0.0, places=9)
            self.assertAlmostEqual(traj['t_s'].iloc[-1], 4.0, places=9)
            # Zeroed at snug gait start gi == t_ref
            self.assertAlmostEqual(traj['left_fwd_m'].iloc[0], 0.0, places=9)
            self.assertAlmostEqual(traj['right_fwd_m'].iloc[0], 0.0, places=9)
            self.assertAlmostEqual(traj['mid_fwd_m'].iloc[0], 0.0, places=9)
            # Final midpoint forward displacement matches walked_m (overhead_travel)
            self.assertAlmostEqual(traj['left_fwd_m'].iloc[-1], 5.0, places=6)
            self.assertAlmostEqual(traj['right_fwd_m'].iloc[-1], 5.2, places=6)
            self.assertAlmostEqual(traj['mid_fwd_m'].iloc[-1], expected_walked, places=6)
            # Midpoint speed == mean of left and right speeds
            np.testing.assert_allclose(
                traj['mid_speed_mps'],
                0.5 * (traj['left_speed_mps'] + traj['right_speed_mps']))

            # Also verify optional 'csv.gz' format works and bad traj_fmt raises
            out_gz = bf.export_step_and_trajectory_tables(
                feet, aligned, d, 's07_s08', traj_fmt='csv.gz')
            self.assertTrue(out_gz['trajectories_path'].endswith('.csv.gz'))
            self.assertTrue(os.path.exists(out_gz['trajectories_path']))
            self.assertEqual(len(pd.read_csv(out_gz['trajectories_path'])), 401)
            with self.assertRaises(ValueError):
                bf.export_step_and_trajectory_tables(
                    feet, aligned, d, 's07_s08', traj_fmt='xlsx')

    def test_export_handles_empty_or_all_missed(self):
        feet = _make_fake_feet()
        aligned = pd.DataFrame(dict(
            trial=[1], rep=[1], bout=[1], distance_m=[5.0],
            start_s=[np.nan], stop_s=[np.nan], walker=[''],
        ))
        with tempfile.TemporaryDirectory() as d:
            out = bf.export_step_and_trajectory_tables(feet, aligned, d, 's99_s98')
            self.assertEqual(len(out['steps_df']), 0)
            self.assertEqual(len(out['peak_opp_vel_steps_df']), 0)
            self.assertEqual(len(out['trajectories_df']), 0)
            self.assertTrue(os.path.exists(out['steps_path']))
            self.assertTrue(os.path.exists(out['peak_opp_vel_steps_path']))
            self.assertTrue(os.path.exists(out['trajectories_path']))


if __name__ == '__main__':
    unittest.main()
