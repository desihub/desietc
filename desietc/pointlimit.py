"""Pointing-limit check for the ETC split decision.

A split commits the telescope to another segment on the same field, which keeps
setting while it tracks. Before committing, check that no pointing limit is
violated at any time during that next segment:

* the Mayall lower dome shutter (when raised): an ELEVATION limit on the
  pointing center (SHUTTER_CENTER_EL, which already includes the beam size);
* optionally, observer-entered NFS constraints (OCS_NFSCONSTRAINTS
  elrange/azrange), applied to the field edge over the whole segment. For
  azimuth, the field edge means the forbidden arc is widened by the field's
  azimuth half-width, asin(sin r / cos el). The ETC does NOT pass these: they
  are start-of-exposure (wind) constraints applied by the NTS, and an azimuth
  range closes at the zenith, where this edge test rejects every field.

If a limit would be violated the ETC stops (reason LIMIT) instead of splitting.
Segments are never shortened to fit the remaining window.

Ported from telemetry_mining support/shutter_check.py (stdlib math only).

Geometry notes: for the observer limits the limiting point is the lower EDGE of
the field, so an edge limit converts to a center limit by adding the field
radius. Elevation is monotonic in |HA|, so its minimum over the segment is at an
endpoint. Azimuth is NOT monotonic in HA, so azimuth limits are checked on a
sampled grid. Elevations are geometric (unrefracted), which errs slightly
towards stopping.
"""
import math

LAT_DEG = 31.0 + 57.0 / 60 + 50.5 / 3600   # Mayall, 31:57:50.5 N
HA_DEG_PER_SEC = 15.041 / 3600.             # sidereal HA rate, as in etc.py._refresh_dar

DESI_FIELD_RADIUS_DEG = 1.6

# Lower dome shutter, when raised: minimum POINTING (field-center) elevation.
# The shutter top edge is at 20 deg. Where the DESI beam crosses the dome slit it
# is ~4.8 m wide (dominated by the 4 m aperture) and reaches 8.5 deg below the
# pointing, as seen from the dome center, so the beam clears the shutter for
# pointings above 20 + 8.5 = 28.5 deg (dec > -30 at transit). Joyce, DESI-doc-9354;
# geometry in DESI-doc-9055. Applied to the pointing center plus the margin, NOT
# to the field edge: the 8.5 deg already includes the field.
SHUTTER_CENTER_EL = 28.5

# Always-on floor on the field center (airmass 3).
EL_LIMIT_HARD = math.degrees(math.asin(1.0 / 3.0))   # 19.47 deg

DEFAULT_MARGIN_DEG = 0.5


def elevation(ha_deg, dec_deg, lat_deg=LAT_DEG):
    """Geometric elevation (deg)."""
    h, d, p = map(math.radians, (ha_deg, dec_deg, lat_deg))
    s = math.sin(p) * math.sin(d) + math.cos(p) * math.cos(d) * math.cos(h)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


def azimuth(ha_deg, dec_deg, lat_deg=LAT_DEG):
    """Azimuth (deg) measured North through East, in [0, 360)."""
    h, d, p = map(math.radians, (ha_deg, dec_deg, lat_deg))
    y = -math.cos(d) * math.sin(h)
    x = math.sin(d) * math.cos(p) - math.cos(d) * math.sin(p) * math.cos(h)
    return math.degrees(math.atan2(y, x)) % 360.0


def _in_block(az_deg, lo_deg, hi_deg, pad_deg=0.0):
    """True if az lies in the arc from lo to hi going East (handles wrap), widened by pad_deg."""
    span = (hi_deg - lo_deg) % 360.0 + 2.0 * pad_deg
    if span >= 360.0:
        return True
    return ((az_deg - lo_deg + pad_deg) % 360.0) <= span


def az_half_width(el_deg, field_radius_deg=DESI_FIELD_RADIUS_DEG):
    """Azimuth half-width (deg) of a circular field of the given radius centered at el_deg."""
    c = math.cos(math.radians(el_deg))
    s = math.sin(math.radians(field_radius_deg))
    if c <= s:
        return 180.0    # field reaches the zenith: it spans every azimuth
    return math.degrees(math.asin(s / c))


def shutter_up(shutter_lower):
    """Map the telemetry 'shutter_lower' value to True if the shutter is raised (blocking).

    'open' means the lower shutter is DOWN (no obstruction); anything else ('closed',
    'not open', ...) is treated as raised. A non-string value is treated as raised.
    """
    if isinstance(shutter_lower, str):
        return shutter_lower.strip().lower() != 'open'
    return True


def observer_limits(elrange, azrange):
    """Convert NFS elrange/azrange to (el_min_deg or None, tuple of forbidden az blocks).

    ICS Observer Console convention: North is AZ=0, East is AZ=90; azrange is the
    ALLOWED arc, taken in the positive direction from the first number to the
    second. A span that is a multiple of 360 is no restriction. Only the lower
    elevation bound is used. None or malformed ranges impose nothing.
    """
    el_min = None
    if elrange is not None and len(elrange) == 2 and elrange[0] is not None and elrange[0] > 0:
        el_min = float(elrange[0])
    blocks = ()
    if azrange is not None and len(azrange) == 2 and None not in azrange:
        lo, hi = float(azrange[0]), float(azrange[1])
        if (hi - lo) % 360.0 != 0.0:
            blocks = ((hi % 360.0, lo % 360.0),)
    return el_min, blocks


def check_segment(ha_deg, dec_deg, seg_secs, shutter_lower, elrange=None, azrange=None,
                  margin_deg=DEFAULT_MARGIN_DEG, field_radius_deg=DESI_FIELD_RADIUS_DEG,
                  sample_step_secs=60.0, lat_deg=LAT_DEG):
    """Check a segment that starts now at hour angle ha_deg and lasts seg_secs.

    Returns (ok, reason). reason describes the binding violation, or 'ok'.
    Observer elevation limits apply to the lower field edge; the shutter limit to the
    pointing center. All get margin_deg.
    """
    limits = [(EL_LIMIT_HARD + margin_deg, 'airmass-3 floor')]
    if shutter_up(shutter_lower):
        limits.append((SHUTTER_CENTER_EL + margin_deg, 'lower dome shutter'))
    obs_el, az_blocks = observer_limits(elrange, azrange)
    if obs_el is not None:
        limits.append((obs_el + field_radius_deg + margin_deg, 'observer elevation limit'))
    el_min, el_reason = max(limits)

    ha0 = (ha_deg + 180.0) % 360.0 - 180.0
    ha1 = ha0 + max(seg_secs, 0.0) * HA_DEG_PER_SEC

    worst_el, worst_ha = min((elevation(h, dec_deg, lat_deg), h) for h in (ha0, ha1))
    if worst_el < el_min:
        return False, (f'{el_reason}: center el {worst_el:.2f} < {el_min:.2f} deg '
                       f'at HA {worst_ha:.2f} deg')

    if az_blocks:
        nstep = max(2, int(math.ceil(max(seg_secs, 0.0) / sample_step_secs)) + 1)
        for i in range(nstep):
            h = ha0 + (ha1 - ha0) * i / (nstep - 1)
            az = azimuth(h, dec_deg, lat_deg)
            pad = az_half_width(elevation(h, dec_deg, lat_deg), field_radius_deg)
            for lo, hi in az_blocks:
                if _in_block(az, lo, hi, pad):
                    return False, (f'observer azimuth limit: az {az:.1f} in blocked '
                                   f'[{lo:.1f}, {hi:.1f}] at HA {h:.2f} deg')
    return True, 'ok'


# ---------------------------------------------------------------------------------------------------
# Dome slit with the dome PARKED at a fixed azimuth (TCS_INFO dome_parked).
#
# With a parked dome every field drifts across the slit as it is tracked. Positions are expressed in
# slit coordinates (same definitions as the Slit Viewer GUI, js/geometry.js):
#   x  across the slit, deg: asin(cos el * sin(az - dome_az)); positive = larger azimuth.
#   s  along the slit, deg from the dome-side horizon: atan2(sin el, cos el * cos(az - dome_az));
#      s = el in the slit plane, 90 at the zenith, > 90 past the zenith on the far side.
# All limits are on the POINTING CENTER and already include their margins.

# Cross-slit limit on the pointing center, from the LBNL drawing "Mayall Dome Slit" (MayallDESI rev A,
# 2026-12-15, with the engineer's notes; ~/telemetry_mining-trunk/support/MayallDESI.pdf). Lengths in feet
# (drawing in mm). Two obstructions:
#   outer dome slit, 8839.2 mm = 29 ft wide at the outer dome radius 15665.5 mm (51.40 ft), centered
#     4 ft above the Dec axis (consistent with the zenith opening below);
#   crane rails, 7946.5 mm (26.07 ft) apart, top 12676.3 mm (41.59 ft) above the Dec axis, 472.2 mm
#     thick, ending 9958.9 mm (32.67 ft) from the axis on the near (horizon) side. The far side needs no
#     rail end: the zenith opening vignettes first.
# The on-axis beam (12.49 ft) is clipped once its edge reaches an obstruction: clear half-width =
# (opening - beam) / 2 / distance. The rails only matter while the beam crosses them; the narrowest
# point over the rail depth counts (the rail end binds at its underside). Compared with the earlier
# KPNO model (B. Marshall 1996/2018: dome radius 54 ft, rails 26 ft apart at 40.25 ft ending ~40 ft from
# the axis), the crane-rail notch moves from el ~42-48 to el ~47-65, the dome slit is wider seen from
# the telescope, and the rails are ~0.15 deg narrower at el 55-65. The limit on the pointing center
# subtracts the DESI field radius (1.6 deg) and an optional margin:
#   el 90-70: 6.94-6.98, el 60: 6.50, minimum 5.72 at el 51 (rails), el 46-20: 7.13-7.39.
MM_PER_FT = 304.8
DOME_RADIUS_FT = 15665.5 / MM_PER_FT          # outer dome radius, where the slit edges are
DOME_SPRING_LINE_FT = 4.0                     # dome center above the center of the Dec axis
DOME_SLIT_FT = 8839.2 / MM_PER_FT             # 29 ft
CRANE_RAIL_HEIGHT_FT = 12676.3 / MM_PER_FT    # top of the rails above the Dec axis
CRANE_RAIL_THICK_FT = 472.2 / MM_PER_FT
CRANE_RAIL_GAP_FT = 7946.5 / MM_PER_FT
CRANE_RAIL_END_FT = 9958.9 / MM_PER_FT        # near-side end of the rails, horizontal distance from the axis
BEAM_FT = 12.49                               # on-axis beam diameter (the mirror size implied by the KPNO table)
SLIT_X_MARGIN_DEG = 0.0           # extra margin on the cross-slit limit
SLIT_HALF_WIDTH_DEG = None        # None = elevation-dependent limit (slit_half_width); a number = constant

# Far end of the slit opening past the zenith: the edge of the zenith opening, 2990.3 mm past the Dec axis
# and 15037.1 mm above it (drawing), i.e. s = 101.25 deg seen from the Dec axis at 50.30 ft.
SLIT_FAR_END_ALONG_FT = 2990.3 / MM_PER_FT
SLIT_FAR_END_UP_FT = 15037.1 / MM_PER_FT
SLIT_FAR_END_DEG = 90.0 + math.degrees(math.atan2(SLIT_FAR_END_ALONG_FT, SLIT_FAR_END_UP_FT))
BEAM_HALF_FAR_END_DEG = math.degrees(math.asin(0.5 * BEAM_FT / math.hypot(SLIT_FAR_END_ALONG_FT, SLIT_FAR_END_UP_FT)))
REENTRY_GRACE_SECS = 300.0         # default re-entry time allowed past the trailing edge (ETCApp slit_reentry_grace)
LEAD_DT_SECS = 10.0                # time step for the cross-slit drift direction (leading_edge_only)
RAIL_DEPTH_STEPS = 8               # heights sampled over the rail depth


def far_side_limit(far_end_deg=SLIT_FAR_END_DEG, field_radius_deg=DESI_FIELD_RADIUS_DEG):
    """Along-slit limit on the pointing center past the zenith: the far end of the opening less the
    on-axis beam half-width there (7.13 deg at 50.3 ft) and the field radius (92.52 for 101.25)."""
    if far_end_deg is None:
        return None
    return far_end_deg - BEAM_HALF_FAR_END_DEG - field_radius_deg


def _rail_half_width(z, h):
    """Clear cross-slit half-width (rad) set by the rails at height h above the Dec axis, or inf."""
    r = 0.5 * BEAM_FT
    sinz, cosz = math.sin(z), math.cos(z)
    d = h * sinz / cosz                               # beam center at height h, from the axis
    a = r / cosz                                      # beam half-length along the slit at that height
    if d <= CRANE_RAIL_END_FT:
        b = r
    elif d - a < CRANE_RAIL_END_FT:
        b = r * math.sqrt(1.0 - ((d - CRANE_RAIL_END_FT) / a) ** 2)
    else:
        return math.inf
    return (0.5 * CRANE_RAIL_GAP_FT - b) / (h / cosz)


def slit_clear_half_width(el_deg):
    """Return (half_deg, obstruction): the cross-slit offset at which the on-axis beam starts to be
    vignetted, at elevation el_deg, and the obstruction, 'dome' or 'crane rails' (whichever is smaller)."""
    r = 0.5 * BEAM_FT
    z = math.radians(max(1e-4, 90.0 - el_deg))
    sinz, cosz = math.sin(z), math.cos(z)
    dist = DOME_RADIUS_FT * math.sin(z + math.asin(DOME_SPRING_LINE_FT / DOME_RADIUS_FT * sinz)) / sinz
    dome = math.degrees((0.5 * DOME_SLIT_FT - r) / dist)
    rail = math.inf
    if cosz > 0:
        for i in range(RAIL_DEPTH_STEPS + 1):
            h = CRANE_RAIL_HEIGHT_FT - CRANE_RAIL_THICK_FT * i / RAIL_DEPTH_STEPS
            rail = min(rail, math.degrees(_rail_half_width(z, h)))
    return (rail, 'crane rails') if rail < dome else (dome, 'dome')


def slit_half_width(el_deg, field_radius_deg=DESI_FIELD_RADIUS_DEG, x_margin_deg=SLIT_X_MARGIN_DEG):
    """Cross-slit limit on the pointing center at elevation el_deg: (half_deg, obstruction)."""
    half, what = slit_clear_half_width(el_deg)
    return half - field_radius_deg - x_margin_deg, what


def slit_coords(az_deg, el_deg, dome_az_deg):
    """Return (x, s) in degrees: across and along the slit of a dome at dome_az_deg."""
    dz = math.radians(az_deg - dome_az_deg)
    e = math.radians(el_deg)
    sx = math.cos(e) * math.sin(dz)
    x = math.degrees(math.asin(max(-1.0, min(1.0, sx))))
    s = math.degrees(math.atan2(math.sin(e), math.cos(e) * math.cos(dz)))
    return x, s


def slit_violation(ha_deg, dec_deg, dome_az_deg, shutter_lower, margin_deg=DEFAULT_MARGIN_DEG,
                   x_half_deg=SLIT_HALF_WIDTH_DEG, far_side_deg=None, lat_deg=LAT_DEG,
                   x_margin_deg=SLIT_X_MARGIN_DEG, edges=(1, -1)):
    """Return a description of the parked-dome limit violated by the pointing center, or None.

    Limits: |x| > the cross-slit limit (slit_half_width at the current elevation, or the constant
    x_half_deg if given); with the lower shutter raised, s < SHUTTER_CENTER_EL + margin
    (the shutter rotates with the dome, so it limits the along-slit position); the airmass-3 floor
    el < EL_LIMIT_HARD + margin; optionally s > far_side_deg (past the zenith; None = not applied).
    edges: the cross-slit edges tested, +1 = az + edge, -1 = az - edge (default both).
    """
    el = elevation(ha_deg, dec_deg, lat_deg)
    az = azimuth(ha_deg, dec_deg, lat_deg)
    x, s = slit_coords(az, el, dome_az_deg)
    if x_half_deg is None:
        half, what = slit_half_width(el, x_margin_deg=x_margin_deg)
    else:
        half, what = x_half_deg, 'constant'
    if 1 in edges and x > half:
        return f'dome slit edge (az +, {what}): x {x:.2f} > {half:.2f} deg at el {el:.1f}'
    if -1 in edges and x < -half:
        return f'dome slit edge (az -, {what}): x {x:.2f} < {-half:.2f} deg at el {el:.1f}'
    if shutter_up(shutter_lower) and s < SHUTTER_CENTER_EL + margin_deg:
        return f'lower dome shutter: s {s:.2f} < {SHUTTER_CENTER_EL + margin_deg:.2f} deg'
    if el < EL_LIMIT_HARD + margin_deg:
        return f'airmass-3 floor: el {el:.2f} < {EL_LIMIT_HARD + margin_deg:.2f} deg'
    if far_side_deg is not None and s > far_side_deg:
        return f'past the zenith: s {s:.2f} > {far_side_deg:.2f} deg'
    return None


def time_to_slit_limit(ha_deg, dec_deg, dome_az_deg, shutter_lower, horizon_secs=6 * 3600.,
                       step_secs=20.0, margin_deg=DEFAULT_MARGIN_DEG, x_half_deg=SLIT_HALF_WIDTH_DEG,
                       far_side_deg=None, lat_deg=LAT_DEG, x_margin_deg=SLIT_X_MARGIN_DEG,
                       leading_edge_only=False, reentry_grace_secs=None):
    """Seconds until a tracked field (HA advancing at the sidereal rate, dec and dome fixed) first
    violates a parked-dome limit, searching [0, horizon_secs].

    leading_edge_only: test only the cross-slit edge the field moves toward (at each time).
    reentry_grace_secs: with leading_edge_only, a field that starts past the trailing edge must be back
      inside within this time, else it is stopped now (it may turn around outside the slit, e.g. near
      the dome az ~50 turnaround; None = no check).
    Returns (secs, reason): secs = 0 if the pointing is already outside a limit, None if no limit is
    reached within the horizon (reason 'ok'). Coarse steps of step_secs, then bisection to 0.5 s.
    """
    def x_at(ha):
        return slit_coords(azimuth(ha, dec_deg, lat_deg), elevation(ha, dec_deg, lat_deg), dome_az_deg)[0]

    def bad(t):
        ha = ha_deg + t * HA_DEG_PER_SEC
        edges = (1, -1)
        if leading_edge_only:
            # only the cross-slit edge the field is drifting toward: a field that starts past the
            # trailing edge leaves it (with the dome at 180 x increases; at az ~50 it decreases)
            dx = x_at(ha + LEAD_DT_SECS * HA_DEG_PER_SEC) - x_at(ha)
            edges = (1,) if dx > 0 else (-1,) if dx < 0 else (1, -1)
        return slit_violation(ha, dec_deg, dome_az_deg, shutter_lower,
                              margin_deg, x_half_deg, far_side_deg, lat_deg, x_margin_deg, edges)

    why = bad(0.0)
    if why:
        return 0.0, why
    if leading_edge_only and reentry_grace_secs is not None:
        def x_out(t):
            w = slit_violation(ha_deg + t * HA_DEG_PER_SEC, dec_deg, dome_az_deg, shutter_lower,
                               margin_deg, x_half_deg, None, lat_deg, x_margin_deg)
            return w if w and w.startswith('dome slit edge') else None
        why0 = x_out(0.0)
        if why0:
            t = 0.0
            while t < reentry_grace_secs and x_out(t):
                t += LEAD_DT_SECS
            if x_out(t):
                return 0.0, f'{why0} (trailing edge; not back inside within {reentry_grace_secs:.0f}s)'
    prev = 0.0
    t = step_secs
    while t <= horizon_secs:
        why = bad(t)
        if why:
            lo, hi = prev, t
            while hi - lo > 0.5:
                mid = 0.5 * (lo + hi)
                if bad(mid):
                    hi = mid
                else:
                    lo = mid
            return hi, bad(hi)
        prev = t
        t += step_secs
    return None, 'ok'
