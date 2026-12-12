import datetime

try:
    import DOSlib.logger as logging
except ImportError:
    # Fallback when we are not running as a DOS application.
    import logging

import numpy as np

import desietc.util


# Minimum effective time per segment required by Data Systems for an accepted exposure, by requested
# observing CONDITIONS (no minimum for ANY, which includes BACKUP). Used only when a dome-slit deadline
# is active (parked dome), where segments are planned to end before the limit.
MIN_SEGMENT_TEFF = {'DARK': 100.0, 'BRIGHT': 20.0, 'ANY': 0.0}


def plan_to_deadline(need_secs, window_secs, realtime, split_time, overhead_secs, splittable,
                     teff_of=None, min_teff=0.0):
    """Plan the remaining shutter segments of a tile so the last one closes by a deadline.

    All times are seconds from the opening of the CURRENT segment.

    Parameters
    ----------
    need_secs : float
        Open time the ETC projects is needed from this opening (all remaining splits together).
    window_secs : float
        Time from this opening to the deadline (the last allowed shutter close).
    realtime : float
        Time the shutter has been open in this segment.
    split_time : float
        Per-segment cap (cosmics/DAR).
    overhead_secs : float
        Time between a segment's close and the next segment's open (readout).
    splittable : bool
        False: the tile is one segment.
    teff_of : callable or None
        teff_of(secs) -> effective time a segment of secs open time banks (the ETC forecast for the
        current segment, which includes the read-noise penalty of short segments). None = unknown.
    min_teff : float
        Minimum effective time per segment (0 = none).

    Returns
    -------
    dict
        binding : the deadline shortens the tile (False -> plan nothing, use the normal ETC plan).
        n : number of segments from this opening (this one included).
        seg : planned open time per segment.
        stop_now : stop now (deadline passed, or no segment can reach min_teff before it).
        too_short : stop_now because of min_teff (the caller may wait for a reliable forecast).
        why : explanation for logs / the observer alarm.
    """
    plan = dict(binding=False, n=1, seg=need_secs, stop_now=False, too_short=False, why='')
    if window_secs <= realtime:
        plan.update(binding=True, seg=realtime, stop_now=True, why='deadline reached')
        return plan
    # The normal plan: even division of the needed open time into segments of at most split_time.
    n0 = max(1, int(np.ceil(need_secs / split_time))) if splittable else 1
    if need_secs + (n0 - 1) * overhead_secs <= window_secs:
        return plan
    # The deadline binds: the fewest segments of at most split_time that fit the window with the
    # readouts in between (a non-splittable tile is one segment that ends at the deadline).
    n = 1
    seg = window_secs
    if splittable:
        while seg > split_time:
            n += 1
            seg = (window_secs - (n - 1) * overhead_secs) / n
            if seg <= 0:
                n -= 1
                seg = (window_secs - (n - 1) * overhead_secs) / n
                break
    why = f'{n} segment(s) of {seg:.0f}s end at the dome-slit limit'
    # Merge segments while one would bank less than the minimum effective time; merged segments may
    # exceed split_time (an over-long segment is still accepted data, a short one is not).
    if min_teff > 0 and teff_of is not None:
        while n > 1 and teff_of(seg) < min_teff:
            n -= 1
            seg = (window_secs - (n - 1) * overhead_secs) / n
            why = (f'{n} segment(s) of {seg:.0f}s end at the dome-slit limit '
                   f'(merged to reach {min_teff:.0f}s t_eff per segment)')
        if n == 1 and teff_of(window_secs) < min_teff:
            plan.update(binding=True, n=1, seg=window_secs, stop_now=True, too_short=True,
                        why=f'only {teff_of(window_secs):.0f}s t_eff possible before the dome-slit limit '
                            f'(< {min_teff:.0f}s minimum)')
            return plan
    plan.update(binding=True, n=n, seg=max(seg, realtime), why=why)
    return plan


class Accumulator(object):

    SECS_PER_DAY = 86400

    SOURCES = dict(OPEN=0, GFA=1, SKY=2, TICK=3, CLOSE=4)

    def __init__(self, sig_buffer, bg_buffer, grid_resolution, min_exptime_secs=0, max_transcript=10000):
        """Initialize an effective exposure time accumulator.

        Parameters
        ----------
        sig_buffer : MeasurementBuffer
            Buffer containing recent signal throughput measurements
            normalized to one for nominal conditions.
        bg_buffer : MeasurementBuffer
            Buffer containing recent background sky-level measurements
            normalized to one for nominal conditions.
        min_exptime_secs : float
            Minimum allowed spectrograph exposure time in seconds. A stop or split
            request will never be issued until this interval has elapsed after
            the spectrograph shutters open.
        max_transcript : int
            Maximum number of transcript samples that can be recorded.
        """
        self.sig_buffer = sig_buffer
        self.bg_buffer = bg_buffer
        self.grid_resolution = grid_resolution
        self.min_exptime_secs = min_exptime_secs
        # Pointing-limit check, set by etc.py: limit_check(mjd_now, seg_secs, mjd_start=None) -> (ok, reason).
        # None = no check (unchanged behaviour). Not cleared by reset().
        self.limit_check = None
        # Dome-slit deadline (parked dome), set per segment by etc.py: MJD of the last allowed shutter
        # close for this tile, or None (no parked dome / no limit within the search horizon) = unchanged
        # behaviour. split_overhead_secs = readout time between split segments. Not cleared by reset().
        self.slit_deadline_mjd = None
        self.slit_reason = ''
        self.split_overhead_secs = 120.0
        self.min_seg_teff = 0.0
        self.slit_plan = None
        # NTS config (overwritten by setup); defaults reproduce current behaviour (no speed cut).
        self.pUniformity = 0.99
        self.nts_program = 'DARK'
        self.conditions = 'ANY'
        self.speed_floor = 0.0
        self.reset()
        # Initialize a per-exposure transcript of updates.
        self.max_transcript = max_transcript
        self.ntranscript = 0
        self.transcript = np.zeros(max_transcript, dtype=[
            ('mjd', np.float64),
            ('mjd_src', np.float64),
            ('src', np.int32),
            ('signal', np.float32),
            ('background', np.float32),
            ('efftime', np.float32),
            ('realtime', np.float32),
            ('remaining', np.float32),
            ('next_split', np.float32),
        ])

    def reset(self):
        """Reset accumulated quantities.
        """
        self.last_mjd = desietc.util.date_to_mjd(datetime.datetime.utcnow(), utc_offset=0)
        self.last_updated = desietc.util.mjd_to_date(self.last_mjd, utc_offset=0).isoformat()
        self.efftime = self.realtime = self.efftime_tot = self.realtime_tot = 0.
        self.efftime_deflated = self.efftime_tot_deflated = self.proj_efftime_deflated = 0.
        self.signal = self.background = 0.
        self.remaining = self.next_split = self.proj_efftime = 0.
        self.nsplit_remaining = 1
        self.nopen = self.nclose = 0
        self.shutter_is_open = False
        self.shutter_open = []
        self.shutter_close = []
        self.shutter_teff = []
        self.shutter_teff_deflated = []
        self.shutter_treal = []
        self.splittable = False
        self.action = None
        self.mjd_grid = None
        # DAR split / deflation inputs, refreshed per split/frame by etc.py; defaults = current behaviour.
        self.dar_split_time = np.inf     # DAR-driven per-segment cap (min with cosmic cap -> no effect)
        self.f2_p99 = 1.0                # binding-fiber deflation factor (1 = no deflation)
        self.speed_now = None            # current survey speed for the floor check (None = no cut)
        self.binding_petal = self.binding_device = None
        self.split_reason = ''            # split cause for this segment: 'dar'/'cosmics'/'' (FITS ETCSPLC / DB split_reason)
        self.etcstop_reason = ''          # stop cause for this segment: 'EFF'/'MAXTIME'/'FLOOR'/'LIMIT'/'' (FITS ETCSTOP / DB etcstop_reason)

    def setup(self, req_efftime, max_exposure_time, cosmics_split_time, maxsplit, warning_time,
              rdnoise_1ks, pUniformity=0.99, nts_program='DARK', conditions='ANY'):
        """Setup a new sequence of cosmic splits.

        Parameters
        ----------
        req_efftime : float
            The requested target value of the effective exposure time in seconds.
        max_exposure_time : float
            The maximum cummulative exposure time in seconds to allow for this tile,
            summed over all cosmic splits.
        cosmics_split_time : float
            The maximum exposure time in seconds for a single exposure.
        maxsplit : int
            The maximum number of exposures reserved by ICS for this tile.
        warning_time : float
            Warn when a stop or split is expected within this interval in seconds.
        rdnoise_1ks : float
            Nominal read noise relative to 1000s of nominal sky background.
        pUniformity : float
            Completeness/uniformity percentile for the DAR binding fiber (default 0.99 = p99).
            Stored for the DAR-deflation changes; not yet acted on (plumbing).
        nts_program : string
            NTS program (DARK, BRIGHT, BACKUP). Recorded for reference; it does NOT select the
            survey-speed floor (see conditions).
        conditions : string
            Required observing conditions: DARK, BRIGHT or ANY (default); selects the survey-speed
            floor below. Anything unrecognized gives no floor.
        """
        self.req_efftime = req_efftime
        self.max_exposure_time = max_exposure_time
        self.cosmics_split_time = cosmics_split_time
        self.maxsplit = maxsplit
        self.warning_time = warning_time
        self.rdnoise_1ks = rdnoise_1ks
        self.pUniformity = pUniformity
        self.nts_program = nts_program
        self.conditions = conditions
        # Survey-speed floor by requested observing CONDITIONS: DARK 1/5, BRIGHT 1/12, ANY none.
        # The floor is on the SURVEY SPEED (not EFFTIME/EXPTIME). Selected by conditions, NOT by the
        # NTS program name: a program string can be anything (e.g. a tertiary program), and matching
        # on it defaulted such exposures to the strictest floor. Unknown -> no floor (fail open),
        # because a FLOOR stop hands the remainder back to the NTS, which can only reschedule its
        # own DARK/BRIGHT tiles.
        self.speed_floor = {'DARK': 1 / 5.0, 'BRIGHT': 1 / 12.0, 'ANY': 0.0}.get(
            str(conditions or 'ANY').upper(), 0.0)
        # Data Systems minimum effective time per segment, used when a dome-slit deadline is active.
        self.min_seg_teff = MIN_SEGMENT_TEFF.get(str(conditions or 'ANY').upper(), 0.0)
        self.MW_transp = 1.
        self.reset()

    def open(self, timestamp, splittable, max_shutter_time, MW_transp):
        """Open the shutter.

        Parameters
        ----------
        timestamp : datetime.datetime
            The UTC timestamp for this shutter opening.
        splittable : bool
            True if this exposure can be split for cosmics.
        max_shutter_time : float
            The maximum time in seconds that the spectrograph shutters will remain open.
        MW_transp : float
            Transparency factor for Milky Way dust extinction to use for accumulating
            effective exposure time.

        Returns
        -------
        bool
            True if successful, or False if we do not know the state of the shutter.
        """
        self.nopen, self.nclose = len(self.shutter_open), len(self.shutter_close)
        if self.nopen != self.nclose:
            # We do not have a consistent shutter state.
            logging.error(f'open_shutter called after {self.nopen} opens, {self.nclose} closes: will ignore it.')
            return False
        self.splittable = splittable
        self.max_shutter_time = max_shutter_time
        # Fresh segment: clear the split cause; update() sets it if/when this segment ends in a split.
        self.split_reason = ''
        # Pointing-limit check at the split warning: done once per segment; limit_stop_mjd is the
        # planned split time when the check failed and a LIMIT stop has been announced.
        self.limit_warn_checked = False
        self.limit_stop_mjd = None
        self.limit_reason = ''   # why the next segment fails the pointing limits (for the observer alarm)
        self.MW_transp = MW_transp
        # Initialize a MJD grid to use for SNR calculations during this shutter.
        # Grid values are bin centers, with spacing fixed at grid_resolution.
        # The grid covers from now up to the maximum allowed exposure time.
        self.max_remaining = self.max_exposure_time - np.sum(self.shutter_treal)
        if self.max_remaining < self.min_exptime_secs:
            logging.warning(f'Increased max remaining from {self.max_remaining:.1f}s to min exptime {self.min_exptime_secs:.1f}s.')
            self.max_remaining = self.min_exptime_secs
        ngrid = int(np.ceil(self.max_remaining / self.grid_resolution))
        mjd = desietc.util.date_to_mjd(timestamp, utc_offset=0)
        self.mjd_grid = mjd + (np.arange(ngrid) + 0.5) * self.grid_resolution / self.SECS_PER_DAY
        # Initialize signal and background rate grids.
        self.sig_grid = np.zeros_like(self.mjd_grid)
        self.bg_grid = np.zeros_like(self.mjd_grid)
        # Record this shutter opening.
        self.shutter_open.append(mjd)
        self.nopen += 1
        self.shutter_is_open = True
        # Start a new transcript for this exposure.
        self.ntranscript = 0
        # Initial update.
        self.update('OPEN', mjd, mjd)
        logging.info(f'Initialized accumulation with max remaining time {self.max_remaining:.1f}s, ' +
            f'MW transp={self.MW_transp:.4f}, splittable={self.splittable}.')
        return True

    def close(self, timestamp):
        """Close the shutter.

        Parameters
        ----------
        timestamp : datetime.datetime
            The UTC timestamp for this shutter closing.

        Returns
        -------
        bool
            True if successful, or False if we do not know the state of the shutter.
        """
        self.nopen, self.nclose = len(self.shutter_open), len(self.shutter_close)
        if self.nopen != self.nclose + 1:
            # We do not have a consistent shutter state.
            logging.error(f'close_shutter called after {self.nopen} opens, {self.nclose} closes: will ignore it.')
            return False
        # Ignore any previously requested action now that the shutter is closed.
        self.action = None
        self.next_split = 0.
        # Final update.
        mjd = desietc.util.date_to_mjd(timestamp, utc_offset=0)
        self.update('CLOSE', mjd, mjd)
        # Record this shutter closing.
        self.shutter_close.append(mjd)
        self.shutter_teff.append(self.efftime)
        self.shutter_teff_deflated.append(self.efftime_deflated)
        self.shutter_treal.append((mjd - self.shutter_open[-1]) * self.SECS_PER_DAY)
        self.nclose += 1
        self.shutter_is_open = False
        return True

    def update(self, src, mjd_src, mjd_now):
        """Update acumulated quantities.

        Parameters
        ----------
        src : str
            The source of this update, which should be one of the keys to self.SOURCE.
        mjd_src : float
            The MJD time that triggered this update.  For a GFA or SKYCAM frame, this would
            be the time when the shutter closed.
        mjd_now : float
            The MJD time of this update.

        Returns
        -------
        bool
            True if the update was successful.
        """
        # Check for a large delay between the src and now.
        delay = (mjd_now - mjd_src) * self.SECS_PER_DAY
        if delay > 20:
            logging.warning(f'Large update delay from {src}: {delay:.1f}s.')
        # Check the state of the shutter.
        if not self.shutter_is_open:
            logging.error(f'update: called with shutter closed [{self.nopen},{self.nclose}].')
            return False
        elif self.nopen != self.nclose + 1:
            logging.error(f'update: invalid shutter state [{self.nopen},{self.nclose}].')
            return False
        # Ignore updates before the shutter opened.
        mjd_open = self.shutter_open[-1]
        if mjd_now < mjd_open:
            before = (mjd_open - mjd_now) * self.SECS_PER_DAY
            logging.info(f'update: ignoring frame recorded {before:.1f}s before shutter opened.')
            return False
        # Lookup the real and effective time accumulated on all previous splits for this exposure.
        prev_teff = np.sum(self.shutter_teff)
        prev_treal = np.sum(self.shutter_treal)
        # Calculate the MJD when the min exposure time has been reached.
        mjd_min_exptime = mjd_open + self.min_exptime_secs / self.SECS_PER_DAY
        # --- The shutter is open and we have the NTS parameters to use -------------------------
        # Record the timestamp of this update.
        self.last_mjd = mjd_now
        self.last_updated = desietc.util.mjd_to_date(mjd_now, utc_offset=0).isoformat()
        # Get grid index coresponding to the current time.
        inow = np.searchsorted(self.mjd_grid, mjd_now)
        past, future = slice(0, inow + 1), slice(inow, None)
        # Tabulate the signal and background since the most recent shutter opening.
        self.sig_grid[past] = self.sig_buffer.sample_grid(self.mjd_grid[past])
        self.bg_grid[past] = self.bg_buffer.sample_grid(self.mjd_grid[past])
        # Calculate the mean signal and background during this shutter open period.
        self.signal = np.nanmean(self.sig_grid[past])
        self.background = np.nanmean(self.bg_grid[past])
        # Calculate means of auxiliary signal quantities during this shutter open period.
        self.aux_mean = {}
        for aux_name in ('transp_obs', 'transp_zenith', 'ffrac_psf', 'ffrac_elg', 'ffrac_bgs', 'thru_psf', 'thru_elg', 'thru_bgs'):
           self.aux_mean[aux_name] = np.nanmean(
               self.sig_buffer.sample_grid(self.mjd_grid[past], field=aux_name))
        # Calculate the accumulated effective exposure time for this shutter opening in seconds.
        self.realtime = (mjd_now - mjd_open) * self.SECS_PER_DAY
        self.efftime = self.get_efftime(self.realtime, self.signal, self.background)
        logging.info(f'shutter[{self.nopen}] treal={self.realtime:.1f}s, teff={self.efftime:.1f}s' +
            f' [+{prev_teff:.1f}s] using bg={self.background:.3f}, sig={self.signal:.3f}, thru={self.aux_mean["thru_psf"]:.3f}.')
        self.realtime_tot = self.realtime + prev_treal
        self.efftime_tot = self.efftime + prev_teff
        # Deflated (binding-fiber) effective time for the pUniformity guarantee: the deflated counterpart of
        # efftime_tot (= efftime + prev_teff). prev_teff_deflated sums the previous splits just like prev_teff,
        # so earlier splits are retained; with f2_p99 = 1 this equals efftime_tot exactly.
        prev_teff_deflated = np.sum(self.shutter_teff_deflated)
        self.efftime_deflated = self.efftime * self.f2_p99
        self.efftime_tot_deflated = self.efftime_deflated + prev_teff_deflated
        # Have we reached the cutoff time?
        if self.realtime >= self.max_remaining or len(self.mjd_grid[future]) == 0:
            # We have already reached the maximum allowed exposure time.
            self.action = ('stop', 'MAXTIME')
            logging.info(f'Reached max remaining time of {self.max_remaining:.1f}s.')
            self.proj_efftime = self.efftime + prev_teff
            self.remaining = 0.
            self.next_split = 0.
        else:
            # Forecast the future signal and background.
            self.sig_grid[future] = self.sig_buffer.forecast_grid(self.mjd_grid[future])
            self.bg_grid[future] = self.bg_buffer.forecast_grid(self.mjd_grid[future])
            # Calculate accumulated signal and background, assuming the shutter stays open until
            # max_exposure_time.
            n_grid = 1 + np.arange(len(self.mjd_grid))
            accum_sig = np.cumsum(self.sig_grid) / n_grid
            accum_bg = np.cumsum(self.bg_grid) / n_grid
            # Calculate the corresponding accumulated effective exposure time in seconds.
            accum_treal = (self.mjd_grid - mjd_open) * self.SECS_PER_DAY
            accum_teff = self.get_efftime(accum_treal, accum_sig, accum_bg)
            # Deflate the forecast by the binding-fiber acceptance so the stop/split timing targets the
            # p99 fiber (the pUniformity guarantee). f2_p99 is a per-segment constant (midpoint placement
            # for the estimated segment length, set by etc.py._refresh_dar), so holding it over the
            # forecast is correct, not an approximation. f2_p99=1 -> unchanged behaviour.
            accum_teff_deflated = accum_teff * self.f2_p99
            # When do we expect to close the shutter.
            self.action = None
            if self.efftime_deflated + prev_teff_deflated >= self.req_efftime:
                # We have already reached the target for the binding fiber.
                istop = inow
                self.action = ('stop', 'EFF')
                logging.info(f'Reached requested effective time of {self.req_efftime:.1f}s.')
            elif accum_teff_deflated[-1] + prev_teff_deflated < self.req_efftime:
                # We will not reach the target before max_exposure_time.
                istop = len(accum_teff) - 1
                logging.info('Will probably not reach requested SNR before max exposure time.')
            else:
                # We expect to reach the target before mjd_max but are not there yet.
                istop = np.argmax(accum_teff_deflated + prev_teff_deflated >= self.req_efftime)
            # Lookup our expected stop time and time remaining, assuming the shutter stays open.
            mjd_stop = self.mjd_grid[istop]
            # Enforce the minimum exposure time.
            if mjd_stop < mjd_min_exptime:
                if self.action is not None:
                    logging.warning(f'Delaying stop until min exptime of {self.min_exptime_secs}s.')
                    self.action = None
                else:
                    logging.warning(f'Estimated stop occurs before min exptime of {self.min_exptime_secs}s.')
                mjd_stop = mjd_min_exptime
                istop = min(np.searchsorted(self.mjd_grid, mjd_min_exptime), len(self.mjd_grid)-1)
            # Calculate the remaining real time until we expect to stop.
            self.remaining = (mjd_stop - mjd_now) * self.SECS_PER_DAY
            # Calculate the corresponding effective time, including any previous shutters.
            self.proj_efftime = accum_teff[istop] + prev_teff
            self.proj_efftime_deflated = accum_teff_deflated[istop] + prev_teff_deflated
            treal_stop = (mjd_stop - mjd_open) * self.SECS_PER_DAY
            logging.info(f'Will stop in {self.remaining:.1f}s at teff={self.proj_efftime:.1f}s' +
                f' (target={self.req_efftime:.1f}s), treal={treal_stop:.1f}s (max={self.max_remaining:.1f}s).')
            # Calculate how many cosmic splits are remaining if none exceeds the split maximum.
            # This value is frozen once we reach half of the max split time.
            # DAR-aware split cadence: cap the segment at min(cosmic cap, DAR cap). dar_split_time=inf
            # (default) -> cosmic cap only, i.e. unchanged behaviour.
            split_time = min(self.cosmics_split_time, self.dar_split_time)
            if self.realtime < split_time:
                self.nsplit_remaining = int(np.ceil((mjd_stop - mjd_open) * self.SECS_PER_DAY / split_time))
            # Calculate when the next split should be.
            mjd_split = mjd_open + (mjd_stop - mjd_open) / self.nsplit_remaining
            # Enforce the minimum exposure time.
            if mjd_split < mjd_min_exptime:
                logging.warning(f'Delaying split until min exptime of {self.min_exptime_secs}s.')
                mjd_split = mjd_min_exptime
            self.next_split = (mjd_split - mjd_now) * self.SECS_PER_DAY
            if self.next_split > split_time:
                logging.warning(f'Clipping next_split from {self.next_split:.1f}s to {split_time:.1f}s')
                self.next_split = split_time
            if self.action is None and self.nsplit_remaining > 1:
                logging.info(f'Next split ({self.nopen} of {self.nclose+self.nsplit_remaining}) in {self.next_split:.1f}s.')
                if self.splittable and self.next_split <= 0:
                    cause = 'dar split' if self.dar_split_time < self.cosmics_split_time else 'cosmic split'
                    self.action = ('split', cause)
            # Pointing limit (lower dome shutter, on the pointing center): a
            # split commits the telescope to another segment on the same, still-setting field, so check the
            # next segment before committing and stop instead of splitting if it would cross a limit. The
            # segment is never shortened to fit. Next segment = min(split cap, projected remaining), so a
            # tile close to req_efftime is not stopped for a hypothetical full-length segment.
            # A LIMIT stop announced at the split warning (about_to_stop has been sent, so the OCS has
            # ended the visit and will not accept a split) is executed at the planned split time, or
            # earlier if a split comes first, without re-checking.
            if self.limit_stop_mjd is not None and (
                    (self.action is not None and self.action[0] == 'split') or
                    (self.action is None and mjd_now >= self.limit_stop_mjd)):
                self.action = ('stop', 'LIMIT')
                logging.info('Stopping at the planned split for the pointing limit announced at the split warning.')
            # Backstop for a split that was not announced as a stop (no warning sent, or the shutter
            # state changed after the warning): check again at the split itself.
            elif (self.action is not None and self.action[0] == 'split' and self.limit_check is not None
                  and self.slit_deadline_mjd is None):
                next_seg = min(split_time, max(self.remaining, 0.))
                try:
                    ok, why = self.limit_check(mjd_now, next_seg)
                except Exception as e:
                    logging.warning(f'Pointing-limit check failed ({e}); splitting as planned.')
                    ok, why = True, 'check failed'
                if not ok:
                    self.limit_reason = why
                    self.action = ('stop', 'LIMIT')
                    logging.info(f'Next segment of {next_seg:.0f}s would violate a pointing limit ({why}): '
                                 'stopping instead of splitting.')
            # Dome-slit deadline (parked dome, set by etc.py): the last allowed shutter close for this
            # tile, from the first slit-edge / lower-shutter / airmass limit of the tracked field. When
            # it binds, plan the remaining segments to end at it (readouts included), merge segments that
            # would bank less than min_seg_teff, and stop at it (reason LIMIT). While a deadline is set it
            # replaces the pass/fail lower-shutter check above (it already includes the lower shutter).
            # No deadline, or not binding -> the normal plan is unchanged.
            self.slit_plan = None
            if self.slit_deadline_mjd is not None and (self.action is None or self.action[0] == 'split'):
                # Forecast effective time vs open time of this segment (accum_treal/accum_teff above).
                def teff_of(secs, _t=accum_treal, _e=accum_teff):
                    return float(np.interp(secs, _t, _e))
                plan = plan_to_deadline(
                    need_secs=(mjd_stop - mjd_open) * self.SECS_PER_DAY,
                    window_secs=(self.slit_deadline_mjd - mjd_open) * self.SECS_PER_DAY,
                    realtime=self.realtime, split_time=split_time,
                    overhead_secs=self.split_overhead_secs, splittable=self.splittable,
                    teff_of=teff_of, min_teff=self.min_seg_teff)
                if plan['binding']:
                    self.slit_plan = plan
                    seg, n = plan['seg'], plan['n']
                    self.nsplit_remaining = n
                    self.remaining = max(n * seg - self.realtime, 0.)
                    self.next_split = max(seg - self.realtime, 0.) if n > 1 else 0.
                    iseg = min(np.searchsorted(self.mjd_grid, mjd_open + seg / self.SECS_PER_DAY),
                               len(self.mjd_grid) - 1)
                    self.proj_efftime = accum_teff[iseg] * n + prev_teff
                    self.proj_efftime_deflated = accum_teff_deflated[iseg] * n + prev_teff_deflated
                    # A min-t_eff stop acts only once this segment has its own data (the forecast at
                    # the opening may still reflect the previous tile); the deadline itself never waits.
                    min_teff_stop = plan['too_short'] and self.realtime >= 60
                    if (plan['stop_now'] and not plan['too_short']) or min_teff_stop or \
                            (n == 1 and self.realtime >= seg):
                        self.action = ('stop', 'LIMIT')
                        self.limit_reason = f'{self.slit_reason}; {plan["why"]}'
                        logging.info(f'Stopping for the dome-slit limit: {self.limit_reason}.')
                    elif n > 1 and self.realtime >= seg and self.splittable:
                        self.action = ('split', 'dome-slit plan')
                        logging.info(f'Splitting for the dome-slit plan: {plan["why"]}.')
                    else:
                        self.action = None
                    logging.info(f'Dome-slit plan: {plan["why"]}; segment {self.realtime:.0f}/{seg:.0f}s '
                                 f'({self.slit_reason}).')
            # Survey-speed floor (Change 3): when the running speed is below the program floor, stop and
            # hand the remainder back to the NTS instead of splitting/continuing. Fail-safe: acts only when
            # a floor is set (>0; BACKUP has 0) and a speed has been provided, never before min exptime, and
            # never overrides a target- or max-time stop.
            if ((self.action is None or self.action[0] == 'split')
                    and self.speed_floor > 0 and self.speed_now is not None
                    and self.speed_now < self.speed_floor
                    and self.realtime >= self.min_exptime_secs):
                self.action = ('stop', 'FLOOR')
                logging.info(f'Survey speed {self.speed_now:.3f} below floor {self.speed_floor:.3f}: '
                             'stopping and rescheduling the remainder.')
            # Are we about to stop or split?
            if self.action is None and self.slit_plan is not None:
                # Dome-slit plan: warn before the planned split, or before the stop at the limit.
                if self.slit_plan['seg'] - self.realtime <= self.warning_time:
                    if self.slit_plan['n'] > 1 and self.splittable:
                        self.action = ('warn-split', 'about to split (dome-slit plan)')
                    else:
                        self.action = ('warn-stop', f'about to reach a pointing limit ({self.slit_reason})')
            elif self.action is None:
                if (self.next_split <= self.warning_time and self.splittable and self.nsplit_remaining > 1
                        and not self.limit_warn_checked and self.limit_check is not None
                        and self.slit_deadline_mjd is None):
                    # Check the segment the split would start, once, at the split warning, so a stop can be
                    # announced (about_to_stop) instead of a split, which lets the OCS prepare the next tile.
                    self.limit_warn_checked = True
                    mjd_split = mjd_now + self.next_split / self.SECS_PER_DAY
                    next_seg = min(split_time, max(self.remaining - self.next_split, 0.))
                    try:
                        ok, why = self.limit_check(mjd_now, next_seg, mjd_start=mjd_split)
                    except Exception as e:
                        logging.warning(f'Pointing-limit check failed ({e}); warning of a split as planned.')
                        ok, why = True, 'check failed'
                    if not ok:
                        self.limit_stop_mjd = mjd_split
                        self.limit_reason = why
                        logging.info(f'Next segment of {next_seg:.0f}s would violate a pointing limit ({why}): '
                                     f'announcing a stop in {self.next_split:.0f}s instead of a split.')
                if self.limit_stop_mjd is not None:
                    self.action = ('warn-stop', f'about to reach a pointing limit ({self.limit_reason})')
                elif self.realtime + self.warning_time >= self.max_remaining:
                    self.action = ('warn-stop', 'about to reach max_exposure_time')
                elif self.remaining <= self.warning_time:
                    self.action = ('warn-stop', 'about to reach req_efftime')
                elif self.next_split <= self.warning_time and self.splittable:
                    self.action = ('warn-split', 'about to split')
        if self.action is not None:
            logging.info(f'Recommended action is {self.action}.')
        # Record this segment's split/stop cause (-> FITS ETCSPLC/ETCSTOP, DB split_reason/etcstop_reason,
        # etc_telemetry): why THIS shutter closes. split_reason is 'dar'/'cosmics' on a split (else ''),
        # etcstop_reason is 'EFF'/'MAXTIME'/'FLOOR'/'LIMIT' on a stop (else ''); the two are mutually exclusive.
        # Derived from the final action each update so a stop (incl. the speed-floor override of a split)
        # correctly clears a stale split cause. Kept in their own attributes because save_exposure_summary
        # reads them after accum.close() nulls action.
        if self.action is not None and self.action[0] == 'split':
            self.split_reason = 'dar' if self.dar_split_time < self.cosmics_split_time else 'cosmics'
            self.etcstop_reason = ''
        elif self.action is not None and self.action[0] == 'stop':
            self.split_reason = ''
            self.etcstop_reason = self.action[1]   # 'EFF' / 'MAXTIME' / 'FLOOR' / 'LIMIT'
        # Save this update to the transcript.
        if self.ntranscript == self.max_transcript:
            logging.warn(f'Accumulator transcript full with {self.ntranscript} entries.')
        elif self.ntranscript < self.max_transcript:
            src = self.SOURCES.get(src, -1)
            self.transcript[self.ntranscript] = (
                mjd_now, mjd_src, src, self.signal, self.background,
                self.efftime, self.realtime, self.remaining, self.next_split)
        self.ntranscript += 1

        return True

    def save_transcript(self):
        # Replace 64-bit MJD fields with 32-bit offsets in seconds relative to the initial MJD value.
        mjd0 = float(self.transcript['mjd'][0])
        N = self.ntranscript
        D = dict(
            mjd0=mjd0,
            dt=np.float32((self.transcript[:N]['mjd'] - mjd0) * self.SECS_PER_DAY),
            dt_src=np.float32((self.transcript[:N]['mjd_src'] - mjd0) * self.SECS_PER_DAY))
        for field in self.transcript.dtype.names:
            if field in ('mjd', 'mjd_src'):
                continue
            D[field] = self.transcript[:N][field]
        return D

    def get_efftime(self, realtime, signal, background, scale=1.05960):
        """Calculate the effective exposure time corresponding to the specified real
        exposure time, accumulated signal and background rates, and their nominal values
        and MW transparency specified in the last call to :meth:`setup_exposure`.

        The scale factor is used to apply a global recalibration of effective times based
        on comparisons with offline reductions. For the history of changes to this value,
        see issues #4 and #11.
        """
        sig_factor = self.MW_transp * signal
        rdnoise = self.rdnoise_1ks * 1000 / np.maximum(0.1, realtime)
        bg_factor = (background + rdnoise) / (1 + self.rdnoise_1ks)
        return scale * realtime * sig_factor ** 2 / bg_factor
