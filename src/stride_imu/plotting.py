import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import Locator
from typing import Any, Dict
from .inertial import GRAVITY, Strides

# Foot colours and shared y-axis ceilings for the per-bout speed panels
# (make_bout_axes / draw_bout_block below). These defaults cap every panel so
# figures compare directly across trials; callers can override per draw call
# (the batch sets them at the top of the script).
side_color = {'left': 'tab:blue', 'right': 'tab:red'}
ACCEL_YMAX = 60.0       # m/s^2, |A| ceiling
FOOTSPEED_YMAX = 4.5    # m/s, foot speed |V| ceiling
STEPSPEED_YMAX = 1.75   # m/s, step speed ceiling

def plt_ltrl_frwd_strides(strides: 'Strides', show: bool = True):
    """Plot lateral vs forward strides."""
    ltrl = strides.ltrl
    frwd = strides.frwd
    n = ltrl.shape[0]
    colors = plt.cm.jet(np.linspace(0, 1, ltrl.shape[1]))
    if show:
        plt.figure()
    for i in range(ltrl.shape[1]):
        plt.plot(ltrl[:,i], frwd[:,i], color=colors[i])

    plt.scatter(ltrl[-1,:], frwd[-1,:], s=20,marker='o')
    plt.grid(True)
    plt.ylabel('Frwd [m]')
    plt.xlabel('Ltrl [m]')
    if show:
        plt.show()

def plt_frwd_elev_strides(strides: 'Strides', show: bool = True):
    """Plot forward vs elevation strides."""
    frwd = strides.frwd
    elev = strides.elev
    n = frwd.shape[1]
    colors = plt.cm.jet(np.linspace(0, 1, n))
    if show:
        plt.figure()
    for i in range(n):
        elev_i = elev[:,i]
        delev = np.diff(elev_i)
        NN = np.where(delev != 0)[0]
        if NN.size > 0:
            NN = NN[-1] + 1
            elev_i = elev_i[:NN]
            err = elev_i[-1]
            elev_i = elev_i - np.linspace(0, err, NN)
            elev_i = np.pad(elev_i, (0, frwd.shape[0] - NN), 'constant')
        plt.plot(-elev_i, color=colors[i])
        plt.plot(frwd[-1, i], -elev_i[-1], 'ko', markerfacecolor='k', markersize=5)
    plt.grid(True)
    plt.ylabel('Elevation [m]')
    plt.xlabel('Forward [m]')
    if show:
        plt.show()

def plt_stride_var(strides: 'Strides', show: bool = True):
    """Plot stride variability ellipse and points."""
    ltrl = strides.ltrl
    frwd = strides.frwd

    # Handle empty strides
    if ltrl.size == 0 or frwd.size == 0:
        if show:
            plt.figure()
        plt.grid(True)
        plt.ylabel('Frwd [m]')
        plt.xlabel('Ltrl [m]')
        plt.title('No strides detected')
        if show:
            plt.show()
        return

    # Extract final position for each stride
    if ltrl.ndim == 2:
        ltrl = ltrl[-1,:]
        frwd = frwd[-1,:]

    cx, cy, ex, ey, covar = compute_cov(ltrl, frwd)
    colors = plt.cm.jet(np.linspace(0, 1, len(ltrl)))
    if show:
        plt.figure()
    for i in range(len(ltrl)):
        plt.plot(cx[i], cy[i], 'o', markeredgecolor='k', markerfacecolor=colors[i], markersize=5)
    plt.plot(ex, ey, color='r', linewidth=3)
    plt.grid(True)
    plt.ylabel('Frwd [m]')
    plt.xlabel('Ltrl [m]')
    plt.axis('equal')
    if show:
        plt.show()

def plt_walk_info_position(walk_info,s=5):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # Plot the points
    P = walk_info.P
    X = P[:,0]
    Y = P[:,1]
    Z = P[:,2]
    ff = walk_info.FF
    ax.scatter(X[ff], Y[ff], Z[ff], c='blue', marker='.', s=s)
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')
    ax.set_title('3D IMU Position')
    plt.show()
	
def compute_cov(x, y, shift_to_zero=True):
    x = np.asarray(x)
    y = np.asarray(y)
    data = np.column_stack([x, y])
    data_center = np.mean(data, axis=0)
    data = data - data_center
    sigma = 1
    from scipy.stats import chi2, norm
    confidence_value = norm.cdf(sigma) - norm.cdf(-sigma)
    scale = chi2.ppf(confidence_value, 2)
    covar = np.cov(data, rowvar=False) * scale
    vals, vecs = np.linalg.eigh(covar)
    t = np.linspace(0, 2 * np.pi, 100)
    e = np.array([np.cos(t), np.sin(t)])
    VV = vecs @ np.diag(np.sqrt(vals))
    e = VV @ e
    ex = e[0, :]
    ey = e[1, :]
    cx = data[:, 0]
    cy = data[:, 1]
    if not shift_to_zero:
        ex = ex + np.mean(x)
        ey = ey + np.mean(y)
        cx = cx + np.mean(x)
        cy = cy + np.mean(y)
    return cx, cy, ex, ey, covar


# ---------------------------------------------------------------------------
# Per-bout speed panel (raw accel / foot speed / step speed), shared by the
# Brock velocity demo, the batch, and brock_analysis.ipynb. Each draw_* takes a
# matplotlib axis and a `data` dict (as built by brock_functions.bout_sync_strides_steps
# / the notebook): keys period, t, t_ref, t0_abs, sides[side]={Vm,Am,ff_idx,ff_t,
# ff_v}, step_sides[side]={t,v}, steps (steps_from_strides output). The time axis
# is referenced to the SNUG-UP sample (t=0 = best estimate of gait start); the
# manually-clipped pre-walk time sits at negative t, and |A| / |V| / step speed
# all share this axis.
# ---------------------------------------------------------------------------

class EndSampleLocator(Locator):
    """Only first/last round sample indices inside the current view.

    Hundreds for normal bout spans; tens/units if zoomed into fewer than two
    hundred-sample ticks. A live locator also handles inspector zoom/redraw.
    """
    def tick_values(self, vmin, vmax):
        lo, hi = sorted((vmin, vmax))
        for step in (100, 10, 1):
            first, last = np.ceil(lo / step) * step, np.floor(hi / step) * step
            if first < last:
                return np.array([first, last])
        return np.array([first]) if first <= last else np.array([])

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())


def draw_accel(ax, data, ymax=ACCEL_YMAX, legend=True):
    """Row 1: raw body-frame accelerometer magnitude |A| per foot. Impact spikes
    mark contacts; pre-walk box-handling shows up as activity left of t=0 (the
    snug-up gait start). Carries the absolute-sample-index secondary axis."""
    period, t0_abs = data['period'], data['t0_abs']
    ax.axvline(0, color='k', lw=0.8, ls=':', alpha=0.6)
    ax.axhline(GRAVITY, color='gray', lw=0.6, ls='--', alpha=0.5)
    for side in ['left', 'right']:
        ax.plot(data['t'], data['sides'][side]['Am'], lw=0.6,
                color=side_color[side], alpha=0.85, label=f'{side} |A|')
    secax = ax.secondary_xaxis(
        'top', functions=(lambda x, o=t0_abs: x / period + o,
                          lambda s, o=t0_abs: (s - o) * period))
    secax.set_xlabel('absolute sample index', fontsize=8)
    secax.xaxis.set_major_locator(EndSampleLocator())
    secax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}'))
    ax.set_ylabel(r'|A| [m/s$^2$]')
    ax.set_ylim(0, ymax)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=8, loc='upper right', ncols=2)


PRE_GAIT_COLOR = '#8c959f'      # = the omnibus 'expected' grey


def shade_pre_gait(ax, label=False):
    """Grey band over t < 0 (before the snug gait start): context only, not
    analysed. Hollow grey circles in that band are standing contacts."""
    ax.axvspan(-1e3, 0, color=PRE_GAIT_COLOR, alpha=0.10, lw=0, zorder=0)
    if label:
        ax.text(0.0, 0.97, 'before gait start: not analysed  ',
                transform=ax.get_xaxis_transform(), ha='right', va='top',
                fontsize=7, color=PRE_GAIT_COLOR)


def draw_velocity(ax, data, ymax=FOOTSPEED_YMAX, legend=True):
    """Row 2: |V| per foot with footfall dots and step stars, plus the snug-start
    foot-speed thresholds (horizontal). t=0 is the snug-up gait start."""
    steps = data['steps']
    ax.axvline(0, color='k', lw=0.8, ls=':', alpha=0.6)   # t=0 = snug gait start
    ax.axhline(steps['start_high'], color='gray', lw=0.7, ls='--', alpha=0.6)
    ax.axhline(steps['start_low'], color='gray', lw=0.7, ls=':', alpha=0.6)
    shade_pre_gait(ax, label=True)
    for side in ['left', 'right']:
        s = data['sides'][side]
        ax.plot(data['t'], s['Vm'], lw=0.7, color=side_color[side], alpha=0.85,
                label=f'{side} |V|')
        # contacts at/after the gait start (t=0) are the walk; earlier ones
        # (the standing stance the window keeps as a ZUPT lead-in) are drawn
        # hollow grey: they are not steps and enter no distance/time/speed.
        ff_t, ff_v = np.asarray(s['ff_t'], float), np.asarray(s['ff_v'], float)
        pre = ff_t < -1e-9
        ax.plot(ff_t[~pre], ff_v[~pre], '.', color=side_color[side], ms=9,
                alpha=0.9)
        ax.plot(ff_t[pre], ff_v[pre], 'o', mfc='none', mec=PRE_GAIT_COLOR,
                ms=6, mew=1.0, ls='None')
    for side in ['left', 'right']:
        ss = data['step_sides'][side]
        ax.plot(ss['t'], ss['v'], 'o', color=side_color[side], ms=8, mec='k',
                mew=0.6, linestyle='None',
                label=f'{side} step' if side == 'left' else None)
    ax.set_ylabel('foot speed |V| [m/s]')
    ax.set_ylim(0, ymax)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=8, loc='upper right', ncols=3)


def draw_step_speed(ax, data, ymax=STEPSPEED_YMAX):
    """Row 3: STEP speed (one point per step, at its end), zero-anchored at
    t=0 (the gait start, walker at rest). Draws the standard start-of-foot-flat
    step speed (purple circles) plus — when present in ``data['midstance_steps']``
    — the mid-stance to mid-stance peak-swing speed overlay (teal squares)."""
    steps = data['steps']
    t_step = (steps['end_idx'] - data['t_ref']) * data['period']
    shade_pre_gait(ax)
    ax.plot(np.r_[0.0, t_step], np.r_[0.0, steps['frwd_speed']], 'o-',
            color='tab:purple', lw=1.2, ms=6, mec='k', mew=0.4,
            label='foot-flat step speed')
    ms = data.get('midstance_steps')
    if ms is not None and len(ms.get('frwd_speed', [])):
        t_ms = (ms['end_idx'] - data['t_ref']) * data['period']
        ax.plot(np.r_[0.0, t_ms], np.r_[0.0, ms['frwd_speed']], 's--',
                color='#008b8b', lw=1.3, ms=4.8, mec='#004d57', mew=0.45,
                alpha=0.92, label='mid-stance (peak swing)')
    ax.axvline(0, color='k', lw=0.8, ls=':', alpha=0.6)
    ax.set_ylabel('step speed [m/s]')
    ax.set_ylim(0, ymax)
    ax.grid(alpha=0.3)


def _overhead_span(data, side):
    """(xy, gi, end_i, last_i) for one foot exactly as the overhead uses it:
    the common-frame [lateral, forward] track, the snug-start sample, the
    foot's FARTHEST walking footfall from the start (end of the outbound
    walk), and its last footfall. For a straight walk end_i == last_i; when
    the window also contains a turn and a walk back, aiming at the farthest
    footfall keeps the drawing upright (aiming at the last one flipped the
    foot and collapsed the distance). Fallback: last sample. None if no
    track."""
    steps = data['steps']
    xyz = steps.get(f'{side}_xyz')
    if xyz is None or not len(xyz):
        return None
    xy = xyz[:, :2].astype(float)
    snap = steps.get('start_snap')
    g = int(snap) if snap is not None else 0
    gi = g if 0 <= g < len(xy) else 0
    ff = data['sides'][side].get('ff_idx')
    ff = np.asarray(ff, int) if ff is not None else np.zeros(0, int)
    ff = ff[(ff >= gi) & (ff < len(xy))]
    if not len(ff):
        return xy, gi, len(xy) - 1, len(xy) - 1
    dist = np.hypot(*(xy[ff] - xy[gi]).T)
    return xy, gi, int(ff[np.argmax(dist)]), int(ff[-1])


def overhead_travel(data):
    """Walked distance AS THE OVERHEAD DRAWS IT: each foot's horizontal
    displacement from the snug gait start to its last walking footfall
    (= that foot's final forward Y in the figure). Returns
    {'left': m, 'right': m, 'mean': m, 'came_back': bool}; NaN where a foot
    has no track. The mean of the two feet is the bout's walked distance
    (to the farthest footfall). came_back = the window also holds a walk
    back after a turn (last footfall < 70% of the farthest, on average) -
    usually the bout end should be moved earlier."""
    out, back = {}, []
    for side in ('left', 'right'):
        span = _overhead_span(data, side)
        if span is None:
            out[side] = np.nan
            continue
        xy, gi, end_i, last_i = span
        out[side] = float(np.hypot(*(xy[end_i] - xy[gi])))
        back.append(float(np.hypot(*(xy[last_i] - xy[gi]))))
    vals = [v for v in (out['left'], out['right']) if np.isfinite(v)]
    out['mean'] = float(np.mean(vals)) if vals else np.nan
    out['came_back'] = bool(vals and np.mean(back) < 0.7 * out['mean']
                            and out['mean'] > 1.0)
    return out


def _rotated_overhead_xy(data, side):
    """Return ``(rx, ry, gi, end_i)`` for one foot, rotated about its snug start
    so its direction of travel (start -> farthest walking footfall) points +Y,
    with Y=0 at the snug gait start and lateral offset ``±initial_separation/2``.
    Returns ``None`` if no track exists."""
    span = _overhead_span(data, side)
    if span is None:
        return None
    xy, gi, end_i, _ = span
    sep = float(data.get('initial_separation', 0.2))
    sign = -1.0 if side == 'left' else +1.0
    start = xy[gi].copy()
    d = xy[end_i] - start
    alpha = np.pi / 2 - np.arctan2(d[1], d[0])   # d = (lateral, forward)
    c, s = np.cos(alpha), np.sin(alpha)
    rel = xy - start
    rx = rel[:, 0] * c - rel[:, 1] * s + sign * sep / 2.0
    ry = rel[:, 0] * s + rel[:, 1] * c
    return rx, ry, gi, end_i


def draw_forward_distance(ax, data, expected_m=None, midstance_steps=None):
    """Row 4: Forward distance Y [m] over time (repeated-sigmoid step curves)
    for both feet, using the exact same per-foot walking-axis rotation and
    Y=0 snug-start zeroing as ``draw_overhead()``.

    Small circles mark each foot's foot-flat landing (start of plateau). When
    ``midstance_steps`` (or ``data['midstance_steps']``) is available, teal
    squares mark the opposite foot's peak swing speed directly on the stance
    foot's curve so you can verify by eye that peak swing lands at midstance.
    """
    steps = data['steps']
    period = float(data['period'])
    t_ref = int(data['t_ref'])
    ms = data.get('midstance_steps') if midstance_steps is None else midstance_steps
    peak_idx = (np.asarray(ms['peak_idx'], dtype=float)
                if ms is not None and 'peak_idx' in ms and 'peak_side' in ms
                else np.array([], dtype=float))
    peak_side = (np.asarray(ms['peak_side'])
                 if ms is not None and 'peak_idx' in ms and 'peak_side' in ms
                 else np.array([], dtype=str))
    shade_pre_gait(ax)
    fy_all = []
    for side in ['left', 'right']:
        rot = _rotated_overhead_xy(data, side)
        if rot is None:
            continue
        _rx, ry, gi, _end_i = rot
        idx = np.arange(len(ry), dtype=float)
        t = (idx - t_ref) * period
        fy_all.append(ry[gi:])
        ax.plot(t[gi:], ry[gi:], lw=1.3, color=side_color[side], alpha=0.9)
        sel = steps['leading_foot'] == side
        li = steps['end_idx'][sel].astype(int)
        li = li[(li >= gi) & (li < len(ry))]
        if len(li):
            ax.plot(t[li], ry[li], 'o', color=side_color[side], ms=2.3,
                    mec='k', mew=0.3, ls='None')
        if peak_idx.size:
            opp = 'right' if side == 'left' else 'left'
            pks = peak_idx[peak_side == opp]
            pks = pks[(pks >= gi) & (pks <= len(ry) - 1)]
            if pks.size:
                t_pk = (pks - t_ref) * period
                y_pk = np.interp(pks, idx, ry)
                ax.plot(t_pk, y_pk, 's', color='#008b8b', ms=3.2,
                        mec='#004d57', mew=0.35, ls='None', zorder=5)
    if expected_m is not None and np.isfinite(expected_m):
        ax.axhline(expected_m, color=PRE_GAIT_COLOR, lw=1.1, ls='--', zorder=0)
    ax.axvline(0, color='k', lw=0.8, ls=':', alpha=0.6)
    if fy_all:
        ymax = max(float(f.max()) for f in fy_all)
        if expected_m is not None and np.isfinite(expected_m):
            ymax = max(ymax, float(expected_m))
        ymin = min(float(f.min()) for f in fy_all)
        ax.set_ylim(min(-0.15, ymin - 0.1), ymax * 1.08)
    ax.set_ylabel('forward Y [m]')
    ax.grid(alpha=0.3)


def draw_overhead(ax, data, lat_lim=1.0, equal=False, legend=True,
                  expected_m=None):
    """Top-down foot-position map. Each foot is rotated INDEPENDENTLY so its
    OWN direction of travel — from the snug gait start to its last walking
    contact — points straight up +Y. This is a final, visualization-only rotation
    (the spatial measures in the table come from the shared common frame and are
    untouched); rotating each foot by its own heading keeps both tracks vertical
    even when the two feet's net headings differ by a few degrees.

    Y=0 at the snug gait start, and the drawn path STARTS there — the pre-snug
    stance-drift squiggle is clipped out (it is exactly the drift the snug
    exists to remove). The two feet are drawn `initial_separation` apart at
    that start — left at -sep/2, right at +sep/2 — so +X = the walker's right
    (left foot on the left). Per foot: trajectory (thin), footfall placements
    (dots) and step landings (circles); the snug start is a green plus.

    lat_lim: fixed lateral half-range in metres (cross-trial comparable).
    equal: draw at equal x/y scale (adjustable='box' — the axes box narrows to
    the data's true aspect, so walking tracks appear at honest proportions).
    expected_m: the trial's target distance, drawn as a dashed line.
    Y runs from the start (~0) up to 1.10x the furthest forward point (or the
    target, whichever is further)."""
    steps = data['steps']
    sfoot = steps.get('start_snap_foot')
    fy_all = []
    for side in ['left', 'right']:
        rot = _rotated_overhead_xy(data, side)
        if rot is None:
            continue
        rx, ry, gi, _end_i = rot
        ff = data['sides'][side].get('ff_idx')
        # clip the drawn path at the snug start: pre-snug stance drift is
        # exactly what the snug removes, so it never appears in the view
        fy_all.append(ry[gi:])
        ax.plot(rx[gi:], ry[gi:], lw=0.6, color=side_color[side], alpha=0.5,
                label=f'{side} path')
        if ff is not None and len(ff):
            ffi = ff[(ff >= gi) & (ff < len(rx))]
            ax.plot(rx[ffi], ry[ffi], '.', color=side_color[side], ms=7, alpha=0.9)
        sel = steps['leading_foot'] == side
        li = steps['end_idx'][sel].astype(int)
        li = li[(li >= gi) & (li < len(rx))]
        if len(li):
            ax.plot(rx[li], ry[li], 'o', color=side_color[side], ms=8,
                    mec='k', mew=0.5, ls='None')
        if side == sfoot:
            ax.plot(rx[gi], ry[gi], 'P', color='tab:green', ms=10, mec='k',
                    mew=0.5, ls='None', label='snug start')
    ax.axvline(0, color='gray', lw=0.5, ls=':', alpha=0.5)
    if expected_m is not None and np.isfinite(expected_m):
        ax.axhline(expected_m, color=PRE_GAIT_COLOR, lw=1.4, ls='--', zorder=0,
                   label=f'target {expected_m:g} m')
    ax.set_xlim(-lat_lim, lat_lim)          # fixed for cross-trial comparison
    if fy_all:
        ymax = max(float(f.max()) for f in fy_all)
        if expected_m is not None and np.isfinite(expected_m):
            ymax = max(ymax, float(expected_m))
        ymin = min(float(f.min()) for f in fy_all)
        ax.set_ylim(min(0.0, ymin), ymax * 1.10)     # start (~0) up to 1.10x furthest
    if equal:
        ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('lateral X [m]  (right +)', fontsize=8)
    ax.set_ylabel(r'forward Y [m]  (walk $\uparrow$, 0 = gait start)')
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=6, loc='lower right')


def make_bout_axes(fig, subspec):
    """Lay out one bout inside `subspec`: TWO tall overhead foot-position
    panels on the left (equal-scale narrow strip, then a fixed ±2 m wide view)
    and accel / foot speed / step speed / forward distance stacked on the right.
    Returns (ax_overhead_equal, ax_overhead_wide, ax_accel, ax_vel, ax_step, ax_dist)."""
    gs = subspec.subgridspec(4, 3, width_ratios=[0.40, 0.40, 1.0],
                             wspace=0.32, hspace=0.14)
    ax_over_eq = fig.add_subplot(gs[:, 0])
    ax_over_wide = fig.add_subplot(gs[:, 1])
    ax_acc = fig.add_subplot(gs[0, 2])
    ax_vel = fig.add_subplot(gs[1, 2], sharex=ax_acc)
    ax_step = fig.add_subplot(gs[2, 2], sharex=ax_acc)
    ax_dist = fig.add_subplot(gs[3, 2], sharex=ax_acc)
    return ax_over_eq, ax_over_wide, ax_acc, ax_vel, ax_step, ax_dist


def draw_bout_block(axes, data, ymax=(ACCEL_YMAX, FOOTSPEED_YMAX, STEPSPEED_YMAX),
                    expected_m=None):
    """Fill one bout's axes (from make_bout_axes) — the SAME walk drawn twice
    (true scale ±1 m, and lateral stretched ±2 m), then accel / |V| / step speed
    / forward distance. Accepts either a 6-tuple (with ax_dist) or legacy 5-tuple."""
    if len(axes) == 6:
        ax_over_eq, ax_over_wide, ax_acc, ax_vel, ax_step, ax_dist = axes
    else:
        ax_over_eq, ax_over_wide, ax_acc, ax_vel, ax_step = axes
        ax_dist = None
    draw_overhead(ax_over_eq, data, lat_lim=1.0, equal=True, legend=False,
                  expected_m=expected_m)
    draw_overhead(ax_over_wide, data, lat_lim=2.0, expected_m=expected_m)
    # both panels show the same bout - say so (they read as approach/return)
    ax_over_eq.set_title('true scale', fontsize=8, color='0.3')
    ax_over_wide.set_title('same walk, lateral stretched', fontsize=8, color='0.3')
    ax_over_wide.set_ylabel(None)             # keep the y story on the left one
    draw_accel(ax_acc, data, ymax[0], legend=False)
    draw_velocity(ax_vel, data, ymax[1], legend=False)
    draw_step_speed(ax_step, data, ymax[2])
    ax_acc.tick_params(labelbottom=False)     # shared x: only label the bottom plot
    ax_vel.tick_params(labelbottom=False)
    if ax_dist is not None:
        draw_forward_distance(ax_dist, data, expected_m=expected_m)
        ax_step.tick_params(labelbottom=False)
        ax_bottom = ax_dist
        leg_y = -0.52
    else:
        ax_bottom = ax_step
        leg_y = -0.42
    ax_bottom.set_xlabel('time from snug gait start [s]')
    # one combined legend for the whole right column, OUTSIDE the frames,
    # below the bottom time-series row (under its x-label)
    handles, labels = ax_acc.get_legend_handles_labels()
    hv, lv = ax_vel.get_legend_handles_labels()
    hs, ls = ax_step.get_legend_handles_labels()
    handles += hv + hs; labels += lv + ls
    leg = ax_bottom.legend(handles, labels, fontsize=8, ncols=4, frameon=False,
                           loc='upper center', bbox_to_anchor=(0.5, leg_y))
    for line in leg.get_lines():          # thicker samples than the 0.6pt plots
        line.set_linewidth(1.8)

# ---------------------------------------------------------------------------
# Event-scored session timeline (Brock dataset 2): where were the clicks?
# ---------------------------------------------------------------------------

# One fixed hue per role. Start/Stop are ALSO separated by tick direction (up /
# down) so the pair never relies on colour alone, and 'missed' keeps the red X.
EVENT_COLORS = {'Start': '#1a7f37', 'Stop': '#8250df', 'flag': '#d1242f'}
TIMELINE_COLORS = {'expected': '#8c959f', 'measured': '#1f6feb', 'missed': '#d1242f',
                   'inferred': '#bf8700'}


def assign_bout_times(aligned):
    """Give every expected bout a time, so missed bouts can be placed on a
    time axis alongside the ones that matched a snip.

    Matched bouts sit at their snip midpoint. Missed bouts have no snip, so
    their time is linearly interpolated over the expected-bout sequence index
    from the matched neighbours either side. Missed bouts BEFORE the first
    (or after the last) matched one are extrapolated by the typical spacing
    per bout (median over consecutive matched bouts) - plain interpolation
    clamps them onto the first matched bout, which put a missed trial 1 on
    top of trial 2. Returns (time_s, is_missed).
    """
    seq = np.arange(len(aligned), dtype=float)
    mid = (aligned['start_s'].to_numpy(float) + aligned['stop_s'].to_numpy(float)) / 2
    ok = np.isfinite(mid)
    time_s = mid.copy()
    if ok.any():
        time_s[~ok] = np.interp(seq[~ok], seq[ok], mid[ok])
        so, mo = seq[ok], mid[ok]
        if len(so) >= 2:
            per_bout = np.diff(mo) / np.diff(so)
            spacing = float(np.median(per_bout[per_bout > 0])) if (per_bout > 0).any() else 0.0
            before = ~ok & (seq < so[0])
            after = ~ok & (seq > so[-1])
            time_s[before] = mo[0] - (so[0] - seq[before]) * spacing
            time_s[after] = mo[-1] + (seq[after] - so[-1]) * spacing
    return time_s, ~ok


def pair_status(aligned):
    """Per (trial, rep) matched-bout count. Each rep should yield exactly two
    bouts (one per walker), so a count of 0, 1 or 3+ is the 'uneven pair' flag.
    Returns a dict {(trial, rep): n_matched}."""
    got = aligned.assign(_m=aligned['snip'].notna())
    return got.groupby(['trial', 'rep'])['_m'].sum().to_dict()


def draw_event_timeline(aligned, events, report=None, rows=6, figsize=(14, 13),
                        ymax=14.0, event_band=(-3.2, -1.2), fig=None):
    """Measured vs expected bout distance across EXPERIMENT TIME, over the raw
    button-press stream.

    Answers "where were the clicks?" — every Start/Stop press is drawn beneath
    the bouts, so a red X (missed bout) can be read against whether presses
    actually happened there.

    Each row is a slice of the session: bottom axis = experiment time, top axis
    = expected bout-sequence index (the x of the sequence plot). Grey = expected
    distance, blue = measured, red X = missed. The two bouts of one trial-rep
    are joined by a connector, drawn red/dashed when that rep did not yield the
    expected pair.

    aligned : the align_snips_to_trial_table() 'aligned' frame
    events  : load_events() dict ('label', 'time_s')
    report  : automatically_score_movements_from_events() report; its restarts /
              orphan_stops / short snips get flagged if given.
    """
    time_s, missed = assign_bout_times(aligned)
    t_min = time_s / 60.0
    inferred = (aligned['inferred'].to_numpy(bool) if 'inferred' in aligned
                else np.zeros(len(aligned), bool))
    exp = aligned['distance_m'].to_numpy(float)
    col = 'align_max_m' if 'align_max_m' in aligned else 'measured_m'  # old tables
    meas = aligned[col].to_numpy(float)
    counts = pair_status(aligned)

    ev_t = np.asarray(events['time_s']) / 60.0
    ev_lab = np.asarray(events['label'])
    span_lo = aligned['start_s'].to_numpy(float) / 60.0
    span_hi = aligned['stop_s'].to_numpy(float) / 60.0

    # first bout of every (trial, rep) pair, in table order: the top-axis
    # trial labels anchor to this bout's snip start (positional indices)
    ali = aligned.reset_index(drop=True)
    pair_first = ali.groupby(['trial', 'rep'], sort=False).head(1).index.to_numpy()
    pair_tick_t = np.where(np.isfinite(span_lo[pair_first]),
                           span_lo[pair_first], t_min[pair_first])

    lo, hi = float(np.nanmin(t_min)), float(np.nanmax(t_min))
    edges = np.linspace(lo - 0.5, hi + 0.5, rows + 1)
    if fig is None:
        fig = plt.figure(figsize=figsize)
    axes = fig.subplots(rows, 1)
    axes = np.atleast_1d(axes)
    eb0, eb1 = event_band
    ebm = (eb0 + eb1) / 2

    for r, ax in enumerate(axes):
        x0, x1 = edges[r], edges[r + 1]
        ax.set_xlim(x0, x1)
        ax.set_ylim(eb0 - 0.6, ymax)

        # --- event band: every button press, Start up / Stop down ---
        ax.axhline(ebm, color='0.85', lw=0.8, zorder=0)
        for lab, sign in (('Start', 1), ('Stop', -1)):
            sel = (ev_lab == lab) & (ev_t >= x0) & (ev_t <= x1)
            ax.vlines(ev_t[sel], ebm, ebm + sign * (eb1 - eb0) * 0.45,
                      color=EVENT_COLORS[lab], lw=1.0,
                      label=f'{lab} press' if r == 0 else None, zorder=3)

        # --- accepted snip spans (start press -> stop press) ---
        vis = np.isfinite(span_lo) & (span_hi >= x0) & (span_lo <= x1)
        ax.hlines(np.full(vis.sum(), ebm), span_lo[vis], span_hi[vis],
                  color='0.55', lw=2.4, alpha=0.7,
                  label='paired snip' if r == 0 else None, zorder=2)

        # --- press-stream anomalies from the pairing report ---
        if report is not None and r == 0:
            ax.plot([], [], marker='|', ls='none', color=EVENT_COLORS['flag'],
                    ms=12, mew=2, label='press anomaly')
        if report is not None:
            odd = np.r_[np.asarray(report.get('restarts', []), float),
                        np.asarray(report.get('orphan_stops', []), float)] / 60.0
            odd = odd[(odd >= x0) & (odd <= x1)]
            ax.plot(odd, np.full(len(odd), eb1 + 0.35), marker='v', ls='none',
                    color=EVENT_COLORS['flag'], ms=5, zorder=4)

        # --- trial-rep pair connectors (uneven pairs flagged) ---
        for (trial, rep), n in counts.items():
            sel = ((aligned['trial'] == trial) & (aligned['rep'] == rep)).to_numpy()
            xs = t_min[sel]
            if xs.max() < x0 or xs.min() > x1:
                continue
            even = (n == 2)
            ax.plot(xs, np.full(len(xs), exp[sel][0]),
                    color=TIMELINE_COLORS['expected'] if even else EVENT_COLORS['flag'],
                    lw=1.0 if even else 1.6, ls='-' if even else '--',
                    alpha=0.9, zorder=1)

        # --- expected / measured / missed ---
        win = (t_min >= x0 - 1) & (t_min <= x1 + 1)
        ax.plot(t_min[win], exp[win], '_', color=TIMELINE_COLORS['expected'],
                ms=9, mew=1.6, label='expected' if r == 0 else None, zorder=4)
        mm = win & ~missed & ~inferred
        ax.plot(t_min[mm], meas[mm], 'o', color=TIMELINE_COLORS['measured'],
                ms=4.5, mec='white', mew=0.6,
                label='align max (single-foot excursion)' if r == 0 else None, zorder=5)
        # bouts whose Stop was inferred from the feet settling, not clicked
        mi = win & ~missed & inferred
        ax.plot(t_min[mi], meas[mi], 'D', mfc='none',
                color=TIMELINE_COLORS['inferred'], ms=5.5, mew=1.4,
                label='measured (stop inferred)' if r == 0 else None, zorder=5)
        xx = win & missed
        ax.plot(t_min[xx], exp[xx], 'x', color=TIMELINE_COLORS['missed'],
                ms=9, mew=2.2, label='missed (interp. time)' if r == 0 else None,
                zorder=6)
        # Start press was NOT a go cue: the walker was already moving at the
        # click (negative reaction time) — flagged by flag_jumped_gun() when
        # the aligned table carries the column
        flag = None
        if 'reaction_s' in aligned:
            flag = aligned['reaction_s'].to_numpy(float) < 0
        elif 'jumped_gun' in aligned:
            flag = aligned['jumped_gun'].fillna(False).to_numpy(bool)
        if flag is not None:
            jg = (flag & ~missed & np.isfinite(span_lo)
                  & (span_lo >= x0) & (span_lo <= x1))
            ax.plot(span_lo[jg], np.full(jg.sum(), eb1 + 0.55), marker='^',
                    ls='none', mfc='none', mec='#bf8700', ms=6, mew=1.4,
                    label='press not a go cue (already walking)'
                          if r == 0 else None, zorder=4)

        ax.set_ylabel('distance [m]')
        ax.grid(axis='y', color='0.93', lw=0.6)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

        # --- top axis: expected bout-sequence index, one tick per trial-rep
        # pair, anchored at the START of the pair's first bout (fallback to the
        # interpolated bout time when that first bout is missed) ---
        top = ax.twiny()
        top.set_xlim(x0, x1)
        tk = pair_first[(pair_tick_t >= x0) & (pair_tick_t <= x1)]
        tt = pair_tick_t[(pair_tick_t >= x0) & (pair_tick_t <= x1)]
        top.set_xticks(tt)
        top.set_xticklabels([f'{i}\nT{int(aligned["trial"].iloc[i])}' for i in tk],
                            fontsize=6.5, color='0.35', ha='left')
        top.tick_params(length=2, pad=1)
        for s in ('bottom', 'left', 'right'):
            top.spines[s].set_visible(False)
        top.spines['top'].set_color('0.85')

    axes[-1].set_xlabel('experiment time [min]')
    # title + legend live in dedicated figure space ABOVE all rows, so they
    # never collide with the first row's per-pair top-axis labels
    fig.suptitle('bout distance across experiment time, over the button-press '
                 'stream — top axis: expected bout sequence index / trial',
                 fontsize=10, y=0.995)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=7, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig, axes
