"""Tests for the parked-dome slit limit: geometry (pointlimit), segment planning
(accum.plan_to_deadline) and the accumulator's actions with a deadline.

Run: python -m pytest desietc/test_slitlimit.py
"""
import datetime

import numpy as np
import pytest

from desietc import pointlimit as P
from desietc import accum as A
import desietc.util


# --- geometry: reference values from the Slit Viewer GUI (js/geometry.js) -------------------------

def test_slit_coords_parked_pointing():
    # telescope parked at az 358.8 / el 41.0 with the dome at 178.8: x ~ 0 but far past the zenith
    x, s = P.slit_coords(358.803, 41.022, 178.8)
    assert abs(x) < 0.05
    assert abs(s - 138.98) < 0.05


def test_slit_coords_in_slit_plane():
    x, s = P.slit_coords(180.0, 50.0, 180.0)
    assert abs(x) < 1e-9 and abs(s - 50.0) < 1e-9


def test_time_to_slit_edge_matches_gui():
    # HA 0, Dec 20, dome 180: the field reaches the +x limit (6.96 at el 76.3) after 1772.8 s
    # (GUI geometry.js gives the same)
    secs, why = P.time_to_slit_limit(0.0, 20.0, 180.0, 'open')
    assert abs(secs - 1772.8) < 1
    assert 'slit edge (az +, dome)' in why
    # the constant limit is still available
    secs, why = P.time_to_slit_limit(0.0, 20.0, 180.0, 'open', x_half_deg=6.5)
    assert abs(secs / 60 - 27.6) < 0.1


# Clear half-width (deg) from the LBNL drawing MayallDESI rev A: elevation -> (value, obstruction)
DRAWING_CLEAR = {90: (8.538, 'dome'), 70: (8.578, 'dome'), 60: (8.102, 'crane rails'),
                 51: (7.323, 'crane rails'), 48: (7.782, 'crane rails'), 46: (8.727, 'dome'),
                 30: (8.877, 'dome')}
# The earlier KPNO model ("Four Meter Dome Slit", Marshall 1996/2018) for comparison: rails 9.6 at el 87
# and 7.5 at el 51, dome 8.1-8.4; the drawing has a smaller dome and higher, shorter rails.


def test_clear_half_width_drawing_values():
    for el, (v, what) in DRAWING_CLEAR.items():
        half, w = P.slit_clear_half_width(el)
        assert w == what and abs(half - v) < 0.005, (el, half, w, v, what)


def test_rail_end_binds_at_rail_underside(monkeypatch):
    # at el 48 the beam passes the rail end at the rail top but not at its underside: a zero-thickness
    # rail would give a wider opening
    deep = P.slit_clear_half_width(48)[0]
    monkeypatch.setattr(P, 'CRANE_RAIL_THICK_FT', 0.0)
    assert P.slit_clear_half_width(48)[0] > deep + 0.25


def test_center_limit_values():
    assert abs(P.slit_half_width(90)[0] - 6.938) < 0.005
    assert abs(P.slit_half_width(60)[0] - 6.502) < 0.005
    assert abs(P.slit_half_width(51)[0] - 5.723) < 0.005      # rails, deepest point of the notch
    assert abs(P.slit_half_width(30)[0] - 7.277) < 0.005
    assert abs(P.slit_half_width(90, x_margin_deg=0.3)[0] - 6.638) < 0.005


def test_violated_now_and_none():
    secs, why = P.time_to_slit_limit(0.0, 20.0, 140.0, 'open')     # el 78, daz 40 -> x ~ +7.7: outside now
    assert secs == 0.0
    secs, why = P.time_to_slit_limit(0.0, 20.0, 180.0, 'open', horizon_secs=600)
    assert secs is None and why == 'ok'


def test_lower_shutter_uses_along_slit():
    # low southern field setting in the slit: shutter raised -> s limit 29.0; lowered -> airmass floor
    raised, why_r = P.time_to_slit_limit(20.0, -28.0, 200.0, 'not open', x_half_deg=90)
    lowered, why_l = P.time_to_slit_limit(20.0, -28.0, 200.0, 'open', x_half_deg=90)
    assert 'lower dome shutter' in why_r
    assert 'airmass-3' in why_l
    assert raised < lowered


def test_far_side_limit():
    # zenith opening ends at s 101.25 (drawing): center limit = 101.25 - beam half-width there (7.13)
    # - field (1.6)
    assert abs(P.SLIT_FAR_END_DEG - 101.25) < 0.01
    assert abs(P.far_side_limit() - 92.52) < 0.01
    assert P.far_side_limit(None) is None
    # dome parked at az 50, dec 30 field near transit runs through the zenith inside the slit
    far = P.far_side_limit()
    secs, why = P.time_to_slit_limit(-8.0, 30.0, 50.0, 'open', far_side_deg=far, x_margin_deg=0.5)
    assert 'past the zenith' in why and abs(secs - 2370) < 2
    secs90, _ = P.time_to_slit_limit(-8.0, 30.0, 50.0, 'open', far_side_deg=90.0, x_margin_deg=0.5)
    assert secs90 < secs


def test_leading_edge_only_dome_180():
    # dome 180, field starting past the az - edge in the crane-rail notch (el 49.6, x -5.94 < -5.37):
    # both edges -> stop now; leading edge only -> the az + edge ~46 min later
    secs, why = P.time_to_slit_limit(-6.0, -8.0, 180.0, 'open', x_margin_deg=0.5)
    assert secs == 0.0 and 'az -' in why
    secs, why = P.time_to_slit_limit(-6.0, -8.0, 180.0, 'open', x_margin_deg=0.5, leading_edge_only=True)
    assert 'az +' in why and abs(secs - 2731.6) < 2


def test_leading_edge_only_dome_50():
    # dome 50: fields drift toward the az - edge (x decreases); a field starting past the az + edge
    secs, why = P.time_to_slit_limit(-34.0, 40.0, 50.0, 'open', x_margin_deg=0.5,
                                     far_side_deg=P.far_side_limit())
    assert secs == 0.0 and 'az +' in why
    secs, why = P.time_to_slit_limit(-34.0, 40.0, 50.0, 'open', x_margin_deg=0.5,
                                     far_side_deg=P.far_side_limit(), leading_edge_only=True)
    assert 'az -' in why and abs(secs - 8281) < 2


def test_reentry_grace():
    kw = dict(x_margin_deg=0.5, leading_edge_only=True)
    # dome 180 notch start: back inside within 300 s but not 120 s
    secs, why = P.time_to_slit_limit(-6.0, -8.0, 180.0, 'open', reentry_grace_secs=300, **kw)
    assert 'az +' in why and abs(secs - 2731.6) < 2
    secs, why = P.time_to_slit_limit(-6.0, -8.0, 180.0, 'open', reentry_grace_secs=120, **kw)
    assert secs == 0.0 and 'trailing edge' in why
    # dome 50: dec 60 rises outside the az - edge and turns around (HA ~ -58) without entering:
    # without the grace it would run ~89 min vignetted
    far = P.far_side_limit()
    secs, _ = P.time_to_slit_limit(-80.0, 60.0, 50.0, 'not open', far_side_deg=far, **kw)
    assert abs(secs - 5320) < 2
    secs, why = P.time_to_slit_limit(-80.0, 60.0, 50.0, 'not open', far_side_deg=far,
                                     reentry_grace_secs=300, **kw)
    assert secs == 0.0 and 'trailing edge' in why
    # dec 55 from HA -70 re-enters quickly: unchanged
    a = P.time_to_slit_limit(-70.0, 55.0, 50.0, 'not open', far_side_deg=far, **kw)
    b = P.time_to_slit_limit(-70.0, 55.0, 50.0, 'not open', far_side_deg=far, reentry_grace_secs=300, **kw)
    assert a == b and abs(a[0] - 4611) < 2


def test_leading_edge_only_same_when_inside():
    # a field inside the slit reaches the same (leading) edge either way
    a = P.time_to_slit_limit(0.0, 20.0, 180.0, 'open', x_margin_deg=0.5)
    b = P.time_to_slit_limit(0.0, 20.0, 180.0, 'open', x_margin_deg=0.5, leading_edge_only=True)
    assert a == b


# --- plan_to_deadline -------------------------------------------------------------------------------

def plan(**kw):
    args = dict(need_secs=1000, window_secs=5000, realtime=0, split_time=1200, overhead_secs=120,
                splittable=True, teff_of=None, min_teff=0.0)
    args.update(kw)
    return A.plan_to_deadline(**args)


def test_not_binding():
    assert not plan()['binding']
    # 2 segments + 1 readout = 2120 s fits a 2200 s window
    assert not plan(need_secs=2000, window_secs=2200)['binding']


def test_binding_one_segment():
    p = plan(need_secs=1000, window_secs=600)
    assert p['binding'] and p['n'] == 1 and p['seg'] == 600


def test_binding_splits_include_readouts():
    # 1800 s needed, window 1500 s, cap 1200: 2 segments of (1500 - 120)/2 = 690 s
    p = plan(need_secs=1800, window_secs=1500)
    assert p['binding'] and p['n'] == 2 and abs(p['seg'] - 690) < 1e-9
    # the last segment closes at the deadline
    assert abs(p['n'] * p['seg'] + (p['n'] - 1) * 120 - 1500) < 1e-9


def test_merge_for_min_teff():
    # window 1500, cap 600 -> 3 segments of 420 s; at rate 0.2 each banks 84 s < 100 -> merge to 2 x 690
    p = plan(need_secs=3000, window_secs=1500, split_time=600, teff_of=lambda t: 0.2 * t, min_teff=100)
    assert p['n'] == 2 and abs(p['seg'] - 690) < 1e-9
    assert 'merged' in p['why']


def test_stop_now_below_min_teff():
    p = plan(need_secs=3000, window_secs=400, teff_of=lambda t: 0.2 * t, min_teff=100)   # 80 s possible
    assert p['stop_now']


def test_no_min_for_any():
    p = plan(need_secs=3000, window_secs=400, teff_of=lambda t: 0.2 * t, min_teff=0.0)
    assert p['binding'] and not p['stop_now'] and p['seg'] == 400


def test_deadline_passed():
    p = plan(window_secs=100, realtime=120)
    assert p['stop_now']


def test_not_splittable():
    p = plan(need_secs=3000, window_secs=2000, splittable=False)
    assert p['n'] == 1 and p['seg'] == 2000


# --- accumulator with a deadline ----------------------------------------------------------------------

class FlatBuffer:
    """Constant signal or background rate (stub for the GFA/SKY measurement buffers)."""
    def __init__(self, value):
        self.value = value

    def sample_grid(self, mjd_grid, field='value'):
        return np.full(len(mjd_grid), self.value)

    def forecast_grid(self, mjd_grid):
        return np.full(len(mjd_grid), self.value)


def run_tile(deadline_secs, conditions='DARK', signal=1.0, req_efftime=1500, cosmics=1200,
             step=10, tmax=4000):
    acc = A.Accumulator(sig_buffer=FlatBuffer(signal), bg_buffer=FlatBuffer(1.0), grid_resolution=1)
    acc.setup(req_efftime=req_efftime, max_exposure_time=3600, cosmics_split_time=cosmics, maxsplit=4,
              warning_time=90, rdnoise_1ks=0.4, conditions=conditions)
    t0 = datetime.datetime(2026, 12, 12, 4, 0, 0)
    mjd0 = desietc.util.date_to_mjd(t0, utc_offset=0)
    acc.slit_deadline_mjd = None if deadline_secs is None else mjd0 + deadline_secs / 86400
    acc.slit_reason = 'dome slit edge (az +)'
    events, t, open_at = [], 0.0, 0.0
    acc.open(t0, True, 3600, 1.0)
    while t < tmax:
        t += step
        mjd = mjd0 + t / 86400
        acc.update('GFA', mjd, mjd)
        if acc.action and acc.action[0] in ('split', 'stop'):
            events.append((acc.action[0], acc.action[1], round(t - open_at), round(t)))
            acc.close(t0 + datetime.timedelta(seconds=t))
            if acc.action is None and events[-1][0] == 'stop':
                break
            if events[-1][0] == 'stop':
                break
            t += 120                                  # readout
            open_at = t
            acc.open(t0 + datetime.timedelta(seconds=t), True, 3600, 1.0)
        elif acc.action and acc.action[0].startswith('warn'):
            events.append((acc.action[0], acc.action[1], round(t - open_at), round(t)))
    return acc, events


def test_accum_without_deadline_unchanged():
    acc, ev = run_tile(None)
    stops = [e for e in ev if e[0] == 'stop']
    assert stops and stops[-1][1] != 'LIMIT'


def test_accum_stops_at_deadline():
    acc, ev = run_tile(900)
    stops = [e for e in ev if e[0] == 'stop']
    assert stops[-1][1] == 'LIMIT' and stops[-1][3] <= 900
    assert any(e[0] == 'warn-stop' for e in ev)
    assert 'slit' in acc.limit_reason


def test_accum_splits_end_before_deadline():
    # target needs ~1500 s+ of open time with cap 600 -> the plan splits; last close before 2000 s
    acc, ev = run_tile(2000, cosmics=600)
    splits = [e for e in ev if e[0] == 'split']
    stops = [e for e in ev if e[0] == 'stop']
    assert len(splits) >= 1
    assert stops[-1][3] <= 2000
    assert min(acc.shutter_teff) >= 100          # DARK minimum per segment


def test_accum_low_rate_stops_early_for_min_teff():
    # DARK at a low rate: a 400 s window cannot bank 100 s t_eff -> stop at once instead of wasting it
    acc, ev = run_tile(400, signal=0.25)
    stops = [e for e in ev if e[0] == 'stop']
    assert stops[-1][1] == 'LIMIT' and 60 <= stops[-1][3] < 120 and 'minimum' in acc.limit_reason


def test_accum_any_has_no_min_teff():
    acc, ev = run_tile(400, signal=0.25, conditions='ANY')
    stops = [e for e in ev if e[0] == 'stop']
    assert stops[-1][1] == 'LIMIT' and stops[-1][3] == 400


# --- ETC gate: dome_parked AND slit_monitor ------------------------------------------------------------

def deadline_for(x_margin=0.0, acq_ha=0.0, **telem):
    """Run ETCAlgorithm._update_slit_deadline on a stub with HA 0 / Dec 20 / dome 180 (limit 27.6 min).
    The pointing comes from the acquisition (exp_data hour_angle at acq_mjd) and the fiberassign dec."""
    import types
    from desietc import etc as E
    base = dict(dome_az=180.0, tracking=True, shutter_lower='open')
    base.update(telem)
    stub = types.SimpleNamespace(
        pointing_telemetry=base, pointing_telemetry_mjd=61000.0, _slit_dome_az0=None,
        slit_lead_secs=30.0, slit_far_side_deg=None, slit_reentry_grace_secs=300.0, slit_x_margin_deg=x_margin, slit_low_margin_deg=0.5, slit_dome_moved_deg=1.0,
        exp_data=dict(hour_angle=acq_ha, acq_mjd=61000.0), fassign_data=dict(TILEDEC=20.0),
        slit_pointing=None,
        accum=types.SimpleNamespace(slit_deadline_mjd=None, slit_reason='', SECS_PER_DAY=86400.0))
    E.ETCAlgorithm._update_slit_deadline(stub, 61000.0, at_open=True)
    d = stub.accum.slit_deadline_mjd
    deadline_for.advisory = stub.slit_advisory
    deadline_for.pointing = stub.slit_pointing
    return None if d is None else (d - 61000.0) * 86400.0


def test_gate_parked_and_monitor():
    secs = deadline_for(dome_parked=True, slit_monitor=True)
    assert secs is not None and abs(secs - (1772.8 - 30)) < 1


def test_gate_monitor_off_or_missing():
    assert deadline_for(dome_parked=True, slit_monitor=False) is None
    # parked with the monitor off: no deadline, but the limit time is kept for the observer warning
    adv = deadline_for.advisory
    assert adv is not None and abs((adv['mjd'] - 61000.0) * 86400.0 - 1772.8) < 1
    assert 'slit edge' in adv['reason']
    assert deadline_for(dome_parked=True) is None              # older TCSInterface: no slit_monitor
    assert deadline_for(dome_parked=False, slit_monitor=True) is None
    assert deadline_for.advisory is None
    assert deadline_for(dome_parked=True, slit_monitor=True) is not None
    assert deadline_for.advisory is None                         # monitor on: deadline, no advisory
    assert deadline_for(dome_parked='True', slit_monitor='True') is not None   # string values


# --- pointing source, simulation, margin ---------------------------------------------------------------

def test_pointing_from_acquisition_not_tcs():
    # TCS mount_ha/mount_dec (a stowed telescope in a daytime sim) are ignored
    secs = deadline_for(dome_parked=True, slit_monitor=True, mount_ha=-60.0, mount_dec=80.0)
    assert abs(secs - (1772.8 - 30)) < 1
    p = deadline_for.pointing
    assert p['ha'] == 0.0 and p['dec'] == 20.0 and p['dome_az'] == 180.0 and p['sim'] is False


def test_pointing_published_when_not_parked():
    assert deadline_for(dome_parked=False, slit_sim=True) is None
    p = deadline_for.pointing
    assert p is not None and p['sim'] is True and p['dec'] == 20.0


def test_no_acquisition_no_deadline():
    import types
    from desietc import etc as E
    stub = types.SimpleNamespace(
        pointing_telemetry=dict(dome_az=180.0, tracking=True, dome_parked=True, slit_monitor=True),
        pointing_telemetry_mjd=61000.0, _slit_dome_az0=None, slit_lead_secs=30.0, slit_far_side_deg=None, slit_reentry_grace_secs=300.0,
        slit_x_margin_deg=0.0, slit_low_margin_deg=0.5, slit_dome_moved_deg=1.0, exp_data={}, fassign_data={}, slit_pointing=None,
        accum=types.SimpleNamespace(slit_deadline_mjd=None, slit_reason='', SECS_PER_DAY=86400.0))
    E.ETCAlgorithm._update_slit_deadline(stub, 61000.0, at_open=True)
    assert stub.accum.slit_deadline_mjd is None and stub.slit_pointing is None


def test_x_margin_half_degree_is_about_two_minutes():
    # 0.5 deg cross-slit margin (ETCApp default) ~ 2.1 min earlier at dec 20 with the dome at 180
    d0 = deadline_for(dome_parked=True, slit_monitor=True)
    d5 = deadline_for(x_margin=0.5, dome_parked=True, slit_monitor=True)
    assert 1.9 * 60 < d0 - d5 < 2.3 * 60
