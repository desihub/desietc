"""OnlineETC class that intefaces with ICS via callouts implemented by ETCApp.

Original code written by Klaus Honscheid and copied here 16-Feb-2021 from
https://desi.lbl.gov/trac/browser/code/online/ETC/trunk/python/ETC/ETC.py

The ETCApp code is hosted at
https://desi.lbl.gov/trac/browser/code/online/ETC/trunk/python/ETC/ETCApp.py

When this code is run on the mountain under ICS, log messages are written to:

  /data/msdos/dos_home/instances/<instance>/logs/<instance>-ETC-<timestamp>.log

where <instance> is normally "desi_YYYYMMDD" and a new log identified by
<timestamp> is started whenever ETCApp restarts.  The soft link ETC-current.log
points to the most recent log.

OnlineETC uses the following callouts to interact with the ETCApp and the rest of DOS:

  - call_for_acq_image
  - call_for_pm_info
  - call_for_sky_image
  - call_for_gfa_image
  - call_to_update_status
  - call_for_png_dir
  - call_for_exp_dir
  - call_to_request_stop
  - call_to_request_split

The ETCApp keeps the OnlineETC synchronized with data taking by calling the
following methods:

  - prepare_for_exposure: provides NTS params for the next tile to observe

    - start: signals that the GFA acquisition exposure has started

      - start_etc: the spectrograph shutters have just opened
      - stop_etc: the spectrograph shutters have just closed

    - stop: the current exposure has finished and the ETC should save its results

The start/stop_etc methods are called for each cosmic split and the other methods are
called exactly once for each exposure.

The ETC image analysis and exposure-time calculations are handled by a separate
class desietc.etc.ETCAlgorithm that runs in a thread managed by this class.
Synchronization between this worker thread and the main thread that handles
calls to the start/stop/... methods above relies on three threading Events:

  - shutdown: the worker thread exits when this is cleared.
  - image_processing: an exposure that requires ETC tracking is active.
  - etc_processing: the spectrograph shutters are open.

The get_status() method returns a snapshot of our internal attributes, which are
divided into two groups: those updated by the main thread and those updated by
the worker thread.  See the comments in get_status() for details.
"""
import datetime
import sys
import os
import threading
import time
import json

try:
    import DOSlib.logger as logging
except ImportError:
    # Fallback when we are not running as a DOS application.
    import logging

try:
    from DOSlib.PML import SUCCESS, FAILED
except ImportError:
    SUCCESS, FAILED = True, False

import numpy as np

import desietc.etc


# Define a wrapper around utcnow that can be overridden for offline playback
# since the built-in datetime object's methods cannot be overridden directly.
def get_utcnow():
    return datetime.datetime.utcnow()


class OnlineETC():

    def __init__(self, shutdown_event, max_telemetry_secs=2, min_exptime_secs=240):
        """Initialize an ETC instance for use in the ICS online environment.

        Parameters
        ----------
        shutdown_event : threading.Event
            Used to signal that we should shutdown.
        max_telemetry_secs : float
            Maximum allowed time, in seconds, between telemetry updates when an exposure
            is in progress.
        min_exptime_secs : float
            Minimum allowed spectrograph exposure time in seconds. A stop or split
            request will never be issued until this interval has elapsed after
            the spectrograph shutters open (according to the time stamp passed to
            :meth:`start_etc`).
        """
        self.shutdown_event = shutdown_event
        self.min_telemetry_interval = datetime.timedelta(seconds=max_telemetry_secs)

        # Callouts to the ETC application
        self.call_for_acq_image = None
        self.call_for_pm_info = None
        self.call_for_sky_image = None
        self.call_for_gfa_image = None
        self.call_to_update_status = None
        self.call_for_png_dir = None
        self.call_for_exp_dir = None
        self.call_to_request_stop = None
        self.call_to_request_split = None
        self.call_when_about_to_stop = None
        self.call_when_about_to_split = None

        # Per-exposure NTS parameters (set in prepare_for_exposure); defaults reproduce current behaviour.
        self.pUniformity = 0.99
        self.nts_program = 'DARK'
        self.conditions = 'ANY'
        self.use_dynamic_positions = False
        self.esttime = None

        # Initialize the ETC algorithm. This will spawn 6 parallel proccesses (one per GFA)
        # and allocated ~100Mb of shared memory. These resources will be cleared when
        gfa_calib = os.getenv('ETC_GFA_CALIB', None)
        sky_calib = os.getenv('ETC_SKY_CALIB', None)
        if gfa_calib is None or sky_calib is None:
            raise RuntimeError('ETC_GFA_CALIB and ETC_SKY_CALIB must be set.')
        self.ETCalg = desietc.etc.ETCAlgorithm(
            sky_calib=sky_calib, gfa_calib=gfa_calib, min_exptime_secs=min_exptime_secs, parallel=True)
        # Fresh lower-shutter telemetry for the split-time pointing-limit check.
        # call_for_telemetry is attached by ETCApp after construction, so look it up at call time.
        self.ETCalg.telemetry_refresh = lambda: getattr(self, 'call_for_telemetry')()

        # Initialize status variables
        self.expid = None
        self.req_efftime = None
        self.sbprof = None
        self.max_exposure_time = None
        self.cosmics_split_time = None
        self.maxsplit = None
        self.warning_time = None
        self.img_start_time = None
        self.img_stop_time = None
        self.etc_start_time = None
        self.etc_stop_time = None
        self.img_stop_src = None
        self.etc_stop_src = None

        # Create the flags we use to synchronize with the worker thread.
        self.etc_ready = threading.Event()
        self.etc_ready.clear()
        self.image_processing = threading.Event()
        self.image_processing.clear()
        self.etc_processing = threading.Event()
        self.etc_processing.clear()

        # Start the worker thread.
        self.etc_thread = None
        self.start_thread()

    def start_thread(self, max_startup_time=60):
        """Start or restart the ETC worker thread.
        """
        if self.etc_thread is not None and self.etc_thread.is_alive():
            return
        if self.etc_thread is not None:
            logging.error('ETC thread has died so restarting now...')
        self.etc_thread = threading.Thread(target = self._etc)
        self.etc_thread.daemon = True
        self.etc_thread.start()
        # Wait for the ETCAlgorithm to finish its startup.
        elapsed = 0
        while not self.etc_ready.is_set():
            elapsed += 1
            if elapsed ==  max_startup_time:
                raise RuntimeError(f'ETC did not start up after {max_startup_time}s.')
            logging.info(f'[{elapsed}/{max_startup_time}] Waiting for ETC startup...')
            time.sleep(1)
        logging.info('ETCAlgorithm is ready.')

    def _etc(self):
        """This is the ETC algorithm that does the actual work.

        This function normally runs in a separate thread and synchronizes with the
        rest of ICS via two flags: image_processing and etc_processing.

        image_processing is set to indicate that the following are or will soon be available:
         - fiberassign file
         - acquisition image
         - PlateMaker guide stars

        etc_processing is set when the spectrograph shutter has opened so effective exposure
        time tracking should start or resume.

        etc_processing is cleared when the spectrograph shutter has closed so effective exposure
        time tracking should be paused.

        image_processing is cleared to indicate that the sequence of cosmic splits for an
        exposure has finished so we should save our outputs to the exposure directory.

        When image_processing is set, a new status update is generated after:
         - the initial acquisition image has been processed (which takes ~10s in parallel mode)
         - a new guide frame has been processed (which takes ~0.5s)
         - a new sky frame has been processed (which takes ~0.2s)

        The thread that runs this function is started in our constructor.
        """
        logging.info('ETCAlgorithm thread starting.')
        try:
            self.ETCalg.start()
            self.etc_ready.set()
        except Exception as e:
            self.etc_ready.clear()
            logging.error(f'ETCAlgorithm.start failed with: {e}.')

        last_image_processing = last_etc_processing = False
        sent_warn_stop = sent_warn_split = False
        sent_req_stop = sent_req_split = False

        last_telemetry = get_utcnow()

        try:
            while not self.shutdown_event.is_set():

                if self.image_processing.is_set():
                    # An exposure is active.

                    have_new_telemetry = False

                    # Any changes of state to propagate?
                    if not last_image_processing:
                        # A new exposure is starting: pass through prepare_for_exposure args now.
                        self.ETCalg.start_exposure(
                            self.img_start_time, self.expid, self.req_efftime, self.sbprof,
                            self.max_exposure_time, self.cosmics_split_time, self.maxsplit, self.warning_time,
                            pUniformity=self.pUniformity, nts_program=self.nts_program,
                            conditions=self.conditions,
                            use_dynamic_positions=self.use_dynamic_positions, esttime=self.esttime)
                        last_image_processing = True
                        # Set the path where the PNG generated after the acquisition analysis will be written.
                        self.ETCalg.set_image_path(self.call_for_exp_dir(self.expid))
                        # Flush any old GFA and SKY frames.
                        nflush_sky = nflush_gfa = 0
                        while self.call_for_sky_image():
                            nflush_sky += 1
                        while self.call_for_gfa_image():
                            nflush_gfa += 1
                        logging.info(f'Flushed {nflush_sky} SKY, {nflush_gfa} GFA frames.')
                        # Look for the acquisition image and PlateMaker guide stars next.
                        need_acq_image = need_stars = True

                    elif not last_etc_processing and self.etc_processing.is_set():
                        # Shutter just opened.
                        self.ETCalg.open_shutter(
                            self.expid, self.etc_start_time, self.splittable, self.max_shutter_time)
                        last_etc_processing = True
                        sent_warn_stop = sent_warn_split = False
                        sent_req_stop = sent_req_split = False
                        have_new_telemetry = True

                    elif last_etc_processing and not self.etc_processing.is_set():
                        # Shutter just closed.
                        self.ETCalg.close_shutter(self.etc_stop_time)
                        last_etc_processing = False
                        have_new_telemetry = True
                        # Save the ETC outputs for this shutter.
                        self.ETCalg.save_exposure(self.call_for_exp_dir(self.expid))
                        # Reset the PNG output path.
                        self.ETCalg.set_image_path(None)
                        # Start looking for updated PlateMaker guide star locations for the next split.
                        # Any guide frames that arrive before this update will be queued, then processed
                        # using the new locations.
                        need_stars = True

                    # Process a sky frame if available.
                    sky_image = self.call_for_sky_image()
                    if sky_image:
                        temperature = None
                        try:
                            telem = self.call_for_telemetry()
                            if telem:
                                temperature = telem.get('SCR_E_wall_coude', None)
                                logging.info(f'SCR_E_wall_coude temperature = {temperature}')
                                # Lower dome shutter state for the split-time pointing-limit check.
                                self.ETCalg.set_pointing_telemetry(telem, get_utcnow())
                        except Exception as e:
                            logging.error(f'call_for_telemetry failed: {e}')
                        try:
                            self.ETCalg.process_sky_frame(sky_image['image'], get_utcnow(), temperature)
                            have_new_telemetry = True
                        except Exception as e:
                            logging.error(f'process_sky_frame failed: {e}')

                    if need_acq_image:
                        # Process the acquisition image if available.
                        acq_image = self.call_for_acq_image()
                        if acq_image:
                            self.ETCalg.process_acquisition(acq_image['image'])
                            img_path = self.ETCalg.image_path / f'etc-{self.expid:08d}.png'
                            if img_path.exists():
                                self.call_when_image_ready(self.expid, filename=str(img_path))
                            self.ETCalg.read_fiberassign(acq_image['fiberassign'])
                            have_new_telemetry = True
                            need_acq_image = False

                    if need_stars and not need_acq_image:
                        # Process the PlateMaker guide stars if available.
                        pm_info = self.call_for_pm_info()
                        if pm_info:
                            self.ETCalg.set_guide_stars(pm_info['guidestars'])
                            need_stars = False

                    if not need_acq_image and not need_stars:
                        # We have PSF models and guide stars: process a guide frame if available.
                        gfa_image = self.call_for_gfa_image()
                        if gfa_image:
                            try:
                                self.ETCalg.process_guide_frame(gfa_image['image'], get_utcnow())
                                have_new_telemetry = True
                            except Exception as e:
                                logging.error(f'process_guide_frame failed: {e}')

                    # Is there an action to take associated with new telemetry?
                    if have_new_telemetry and self.ETCalg.accum.action is not None:
                        action, cause = self.ETCalg.accum.action
                        if action == 'stop' and not sent_req_stop:
                            self.call_to_request_stop(cause)
                            sent_req_stop = True
                        elif action == 'split' and self.splittable and not sent_req_split:
                            self.call_to_request_split(cause)
                            sent_req_split = True
                        elif action == 'warn-stop' and not sent_warn_stop:
                            self.call_when_about_to_stop(cause)
                            sent_warn_stop = True
                        elif action == 'warn-split' and not sent_warn_split:
                            self.call_when_about_to_split(cause)
                            sent_warn_split = True

                    # Is it time for another telemetry update, even if there is no new data?
                    now = get_utcnow()
                    if self.ETCalg.accum.shutter_is_open:
                        if now - last_telemetry >= self.min_telemetry_interval:
                            mjd_now = desietc.util.date_to_mjd(now, utc_offset=0)
                            self.ETCalg.accum.update('TICK', mjd_now, mjd_now)
                            have_new_telemetry = True

                    if have_new_telemetry:
                        self.call_to_update_status()
                        last_telemetry = now

                else:
                    # No exposure is active.
                    if last_image_processing:
                        # The previous exposure has just ended.
                        if last_etc_processing and not self.etc_processing.is_set():
                            # The shutter just closed for the last time, but we didn't catch it above
                            # because stop() was called too soon after stop_etc(). Do the same
                            # shutter-closed processing here as above.
                            if self.etc_stop_time is None or self.etc_stop_time < self.etc_start_time:
                                # This should never happen...
                                logging.error('Got stop() after start_etc() without any stop_etc().')
                                # We don't know when the shutter closed, so assume it was now.
                                self.etc_stop_time = get_utcnow()
                            else:
                                logging.warning('Got stop_etc() and stop() in rapid fire: ' +
                                    f'{self.img_stop_time - self.etc_stop_time}')
                            self.ETCalg.close_shutter(self.etc_stop_time)
                            last_etc_processing = False
                            have_new_telemetry = True
                            # Save the ETC outputs for this shutter.
                            self.ETCalg.save_exposure(self.call_for_exp_dir(self.expid))
                            # Reset the PNG output path.
                            self.ETCalg.set_image_path(None)
                            last_etc_processing = False
                        # Stop this exposure.
                        self.ETCalg.stop_exposure(self.img_stop_time)
                        last_image_processing = False

                # Need some delay here to allow the main thread to run.
                time.sleep(0.5)

        finally:
            # The shutdown event has been cleared.
            try:
                self.ETCalg.shutdown()
            except Exception as e:
                logging.error(f'ETCalg.shutdown failed: {e}')
            self.etc_ready.clear()
            logging.info('ETC: processing thread exiting after shutdown.')

    def get_exposure_summary(self, expid):
        """Return the ETC exposure summary dictionary for the specified exposure ID.
        Returns an empty dictionary if there is no information available.

        All dictionary keywords are upper case with a maximum length of 8.
        The dictionary is json serializable, so all values are plain python types.

        The header dictionary for an exposure is available shortly after our
        `stop_etc` method is called (but not immediately since it is generated
        asynchronously in our worker thread).  The generated header is stored
        and normally available for the duration of this instance (unless our worker
        thread has to be restarted).
        """
        return self.ETCalg.exposure_summary.get(expid, {})

    def get_status(self):
        """Return the current ETC status.

        Refer to telemetry.md for a description of each variable returned.

        Names used here correspond to columns in the telemetry database, so should be
        descriptive but not too verbose.

        Note that this method is called from the main thread (when changes of state
        are signalled by calls to start, stop, ...), the _etc thread (e.g. after each
        new guide frame) and from ETCApp. Therefore, this method only reads object
        attributes, in order to be thread safe.

        Each variable is updated either by the main thread or by the _etc thread,
        but never both, as indicated in the comments below.

        The returned dictionary contains only JSON serializable python types, so
        timestamps are represented as ISO-format strings and numpy floats are
        converted to python floats.

        Some values are converted to np.float32 below: this just means that they will
        be rounded (to six decimals) before being converted to python floats.
        """
        etc_status = {}

        # These variables are only updated by the main thread #################

        # Flags used to synchronize with the _etc thread.
        etc_status['img_proc'] = self.image_processing.is_set()
        etc_status['etc_proc'] = self.etc_processing.is_set()
        etc_status['etc_ready'] =  self.etc_ready.is_set()

        # Exposure parameters set in prepare_for_exposure()
        etc_status['expid'] = self.expid
        etc_status['req_efftime'] = self.req_efftime
        etc_status['sbprof'] = self.sbprof
        etc_status['max_exptime'] = self.max_exposure_time
        etc_status['cosmics_split'] = self.cosmics_split_time
        etc_status['maxsplit'] = self.maxsplit
        etc_status['warning_time'] = self.warning_time

        # Timestamps updated when start(), stop(), start_etc(), stop_etc() is called.
        etc_status['img_start_time'] = self.img_start_time.isoformat() if self.img_start_time else None
        etc_status['img_stop_time'] = self.img_stop_time.isoformat() if self.img_stop_time else None
        etc_status['etc_start_time'] = self.etc_start_time.isoformat() if self.etc_start_time else None
        etc_status['etc_stop_time'] = self.etc_stop_time.isoformat() if self.etc_stop_time else None

        # Stop sources captured by stop_etc(), stop().
        etc_status['img_stop_src'] = self.img_stop_src
        etc_status['etc_stop_src'] = self.etc_stop_src

        # The remaining variables are only updated by the _etc thread #########

        # Git description of the desietc package being used.
        etc_status['desietc'] = self.ETCalg.git or 'uknown'

        # Counters tracked by ETCalg
        etc_status['gfa_count'] = self.ETCalg.total_gfa_count
        etc_status['sky_count'] = self.ETCalg.total_sky_count
        etc_status['desi_count'] = self.ETCalg.total_desi_count

        # Observing conditions updated after each GFA or SKY frame.
        etc_status['seeing'] = np.float32(self.ETCalg.seeing)
        etc_status['ffrac_psf'] = np.float32(self.ETCalg.ffrac_psf)
        etc_status['ffrac_elg'] = np.float32(self.ETCalg.ffrac_elg)
        etc_status['ffrac_bgs'] = np.float32(self.ETCalg.ffrac_bgs)
        etc_status['ffrac_avg'] = np.float32(self.ETCalg.ffrac_avg)
        etc_status['transp'] = np.float32(self.ETCalg.transp_zenith)
        etc_status['transp_avg'] = np.float32(self.ETCalg.transp_avg)
        etc_status['thru_avg'] = np.float32(self.ETCalg.thru_avg)
        etc_status['skylevel'] = np.float32(self.ETCalg.skylevel)
        etc_status['speed_dark'] = np.float32(self.ETCalg.speed_dark)
        etc_status['speed_bright'] = np.float32(self.ETCalg.speed_bright)
        etc_status['speed_backup'] = np.float32(self.ETCalg.speed_backup)
        etc_status['speed_dark_nts'] = np.float32(self.ETCalg.speed_dark_nts)
        etc_status['speed_bright_nts'] = np.float32(self.ETCalg.speed_bright_nts)
        etc_status['speed_backup_nts'] = np.float32(self.ETCalg.speed_backup_nts)
        # Active-program 20-min survey speed compared against the floor, and the floor itself (speed-floor
        # check). speed_now is None until a speed is available; a FLOOR stop has speed_now < speed_floor.
        etc_status['speed_now'] = (np.float32(self.ETCalg.accum.speed_now)
                                   if self.ETCalg.accum.speed_now is not None else None)
        etc_status['speed_floor'] = np.float32(self.ETCalg.accum.speed_floor)

        # ETC effective exposure time tracking.
        etc_status['last_updated'] = self.ETCalg.accum.last_updated
        etc_status['last_mjd'] = self.ETCalg.accum.last_mjd
        etc_status['efftime'] = np.float32(self.ETCalg.accum.efftime)
        etc_status['realtime'] = np.float32(self.ETCalg.accum.realtime)
        # Accumulation rate = t_eff/exptime (the realized banking rate; distinct from survey speed above).
        _rt = self.ETCalg.accum.realtime
        etc_status['accum_rate'] = np.float32(self.ETCalg.accum.efftime / _rt) if _rt > 0 else np.float32(0)
        etc_status['accum_rate_deflated'] = (np.float32(self.ETCalg.accum.efftime_deflated / _rt)
                                             if _rt > 0 else np.float32(0))
        etc_status['efftime_tot'] = np.float32(self.ETCalg.accum.efftime_tot)
        etc_status['realtime_tot'] = np.float32(self.ETCalg.accum.realtime_tot)
        etc_status['remaining'] = np.float32(self.ETCalg.accum.remaining)
        etc_status['proj_efftime'] = np.float32(self.ETCalg.accum.proj_efftime)
        etc_status['next_split'] = np.float32(self.ETCalg.accum.next_split)
        etc_status['splittable'] = self.ETCalg.accum.splittable
        # DAR deflated (binding-fiber) effective time for the pUniformity guarantee, plus the binding
        # fiber location. With no DAR active these equal the originals / None (unchanged reporting).
        # efftime_deflated mirrors efftime (this shutter); efftime_tot_deflated mirrors efftime_tot (all splits).
        etc_status['efftime_deflated'] = np.float32(self.ETCalg.accum.efftime_deflated)
        etc_status['efftime_tot_deflated'] = np.float32(self.ETCalg.accum.efftime_tot_deflated)
        etc_status['proj_efftime_deflated'] = np.float32(self.ETCalg.accum.proj_efftime_deflated)
        etc_status['binding_petal'] = self.ETCalg.accum.binding_petal
        etc_status['binding_device'] = self.ETCalg.accum.binding_device
        # Split cause for etc_telemetry (DB column split_reason): 'dar'/'cosmics'/'' (no split).
        etc_status['split_reason'] = self.ETCalg.accum.split_reason
        # Stop cause for etc_telemetry (DB column etcstop_reason): 'EFF'/'MAXTIME'/'FLOOR'/'' (no ETC stop).
        etc_status['etcstop_reason'] = self.ETCalg.accum.etcstop_reason

        # Pointing used by the parked-dome slit check (acquisition HA advanced to slit_mjd, tile dec,
        # dome az), None outside an exposure. slit_sim marks a simulated exposure; the Slit Viewer then
        # shows this pointing instead of the (stowed) TCS. Not stored in the telemetry DB.
        sp = self.ETCalg.slit_pointing or {}
        etc_status['slit_ha'] = sp.get('ha')
        etc_status['slit_dec'] = sp.get('dec')
        etc_status['slit_dome_az'] = sp.get('dome_az')
        etc_status['slit_mjd'] = sp.get('mjd')
        etc_status['slit_sim'] = bool(sp.get('sim', False))

        # Per-camera (GFA) transparency monitor, a flat dict updated after each guide frame (None
        # before the first frame). ETCApp publishes it in its own shared variable, not in TELEMETRY.
        etc_status['gfa_transp'] = self.ETCalg.gfa_transp

        # Updated after each stop_etc.
        etc_status['rel_rotrate'] = None

        # Use a roundtrip through json to convert all values to native types.
        etc_status = json.loads(json.dumps(etc_status, cls=desietc.util.NumpyEncoder))

        return etc_status

    def reset(self, all = True, keep_accumulated = False, update_status = True):
        # Dummy call that does nothing, still here in case ETCApp calls it.
        logging.warning('OnlineETC.reset called but does nothing.')

    def _reset(self, all = True, keep_accumulated = False, update_status = True):
        """
        """
        logging.info('OnlineETC.reset')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        # stop processing (if necessary)
        self.etc_processing.clear()

        # accumulated values:
        if keep_accumulated == False or all == True:
            self.ETCalg.reset_counts()
            self.ETCalg.accum.reset()
            self.image_processing.clear()
            #self.img_start_time = None
            #self.img_stop_time = None
            #self.img_stop_src = None

        # reset onlineETC variables
        #self.expid = None
        #self.etc_start_time = None
        #self.etc_stop_time = None
        #self.etc_stop_src = None

        # update status
        if update_status == True:
            self.call_to_update_status()

        return SUCCESS

    def configure(self):
        """
        """
        logging.info('OnlineETC.configure')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        # reset internal variables
        self._reset(all=True)

        return SUCCESS

    def prepare_for_exposure(self, expid, req_efftime, sbprof, max_exposure_time,
                             cosmics_split_time, maxsplit, warning_time=60,
                             pUniformity=0.99, nts_program='DARK', conditions='ANY',
                             use_dynamic_positions=False, esttime=None):
        """Record the observing parameters for the next exposure, usually from NTS.

        The ETC will not see these parameters until the next call to :meth:`start`.

        Parameters
        ----------
        expid : int
            The exposure id reserved for the first shutter opening of this tile.
        req_efftime : float
            The requested target value of the effective exposure time in seconds.
        sbprof : string
            The surface brightness profile to use for FFRAC calculations. Must be one of
            PSF, ELG, BGS, FLT.
        max_exposure_time : float
            The maximum cummulative exposure time in seconds to allow for this tile,
            summed over all cosmic splits.
        cosmics_split_time : float
            The maximum exposure time in seconds for a single exposure.
        maxsplit : int
            The maximum number of exposures reserved by ICS for this tile.
        warning_time : float
            Warn when a stop or split is expected within this interval in seconds.
        conditions : string
            Required observing conditions: DARK, BRIGHT or ANY (default). Selects the
            survey-speed floor (DARK 1/5, BRIGHT 1/12, ANY none). This is the only thing
            it is used for; it is not the NTS program.

        Returns
        -------
        SUCCESS or FAILED
        """
        logging.info(f'OnlineETC.prepare_for_exposure {expid}.')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        # Reset status variables, keep seeing, sky level and transparency values
        self._reset(all=True, update_status=False)

        # Store this exposure's parameters.
        self.expid = expid
        self.req_efftime = req_efftime
        self.sbprof = sbprof
        self.max_exposure_time = max_exposure_time
        self.cosmics_split_time = cosmics_split_time
        self.maxsplit = maxsplit
        self.warning_time = warning_time
        self.pUniformity = pUniformity
        self.nts_program = nts_program
        self.conditions = conditions
        self.use_dynamic_positions = use_dynamic_positions
        self.esttime = esttime

        # Refresh the pointing-limit telemetry so this tile never starts with the previous one's.
        try:
            telem = self.call_for_telemetry()
            if telem:
                self.ETCalg.set_pointing_telemetry(telem, get_utcnow())
        except Exception as e:
            logging.warning(f'prepare_for_exposure: telemetry refresh failed ({e}).')

        # Update our status.
        self.call_to_update_status()

        return SUCCESS

    def start(self, start_time):
        """Start processing the exposure specified in the last call to
        :meth:`prepare_for_exposure`.  The ETC will start looking for an
        acquisition image once this is called.

        Parameters
        ----------
        start_time : datetime.datetime
            UTC timestamp of when exposure processing started for this tile.

        Returns
        -------
        SUCCESS or FAILED
        """
        logging.info(f'OnlineETC.start at {start_time}.')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        if not desietc.util.is_datetime(start_time):
            logging.error(f'Invalid start_time (should be datetime): {start_time}.')
            return FAILED
        self.img_start_time = start_time

        # Signal our worker thread.
        self.image_processing.set()

        # Update our status.
        self.call_to_update_status()

        return SUCCESS

    def start_etc(self, expid, start_time, splittable, max_shutter_time):
        """Signal to the ETC that the spectrograph shutters have just opened.

        The ETC will accumulate effective exposure time until the next call
        to to :meth:`stop_etc` or :meth:`stop`.
        """
        logging.info(f'OnlineETC.start_etc at {start_time}.')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        # Check parameters.
        if not isinstance(expid, int):
            logging.error(f'Invalid expid (should be int): {expid}.')
            return FAILED
        if not desietc.util.is_datetime(start_time):
            logging.error(f'Invalid start_time (should be datetime): {start_time}.')
            return FAILED
        if max_shutter_time <= 0 or max_shutter_time > 6 * 3600:
            logging.error(f'Invalid max_shutter_time: {max_shutter_time}.')
            return FAILED
        self.expid = expid
        self.etc_start_time = start_time
        self.splittable = splittable
        self.max_shutter_time = max_shutter_time

        # Signal our worker thread.
        self.etc_processing.set()

        # Update our status.
        self.call_to_update_status()

        return SUCCESS

    def stop_etc(self, source, stop_time):
        """Signal to the ETC that the spectograph shutters have just closed.

        The ETC will continue processing any new sky or guide frames until
        :meth:`stop` is called.
        """
        logging.info(f'OnlineETC.stop_etc at {stop_time} from "{source}".')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        if not desietc.util.is_datetime(stop_time):
            logging.error(f'Invalid stop_time (should be datetime): {stop_time}.')
            return FAILED
        self.etc_stop_time = stop_time
        self.etc_stop_src = source

        # Signal our worker thread.
        self.etc_processing.clear()

        return SUCCESS

    def stop(self, source, stop_time):
        """Signal to the ETC that the current exposure has stopped.

        The ETC will save its processing history for this exposure after this call.

        In case stop is called while the spectrograph shutters are open,
        log an error and clear etc_processing before clearing image_processing.
        """
        logging.info(f'OnlineETC.stop at {stop_time} from "{source}".')
        # Check that the ETC thread is still running and ready.
        self.start_thread()
        if not self.etc_ready.is_set():
            return FAILED

        if not desietc.util.is_datetime(stop_time):
            logging.error(f'Invalid stop_time (should be datetime): {stop_time}.')
            return FAILED
        self.img_stop_time = stop_time
        self.img_stop_src = source

        if self.etc_processing.is_set():
            logging.error('stop: called before stop_etc.')
            self.etc_stop_time = self.img_stop_time
            self.etc_processing.clear()

        # Signal our worker thread that image processing should start.
        self.image_processing.clear()

        # Update our status.
        self.call_to_update_status()

        return SUCCESS

    def shutdown(self, timeout=30):
        """Terminate our worker thread, which will release ETCalg resources.

        In case the worker thread does not exit within timeout, call ETCalg.shutdown
        directly to force it to release any resources it has allocated.
        """
        logging.info('ETC: shutdown called.')
        # Signal to the worker thread that we are shutting down.
        self.shutdown_event.set()
        if self.etc_thread.is_alive():
            self.etc_thread.join(timeout=timeout)
        if self.etc_thread.is_alive():
            logging.error(f'The ETC worker thread did not exit after {timeout}s.')
            try:
                self.ETCalg.shutdown()
            except Exception as e:
                logging.error(f'ETCalg.shutdown failed with {e}')
        self.etc_ready.clear()
        self.etc_thread = None
        return SUCCESS
