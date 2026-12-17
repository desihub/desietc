"""Tests for the per-camera (GFA) transparency monitor published after each guide frame.

Run: python -m pytest desietc/test_gfa_transp.py
"""
import json

import numpy as np

import desietc.etc as E
import desietc.gfa

nan = np.nan


ONE = np.ones(6)


def test_relative_cancels_common_change():
    # clouds: all cameras drop together -> relative values stay 1
    rel = E.gfa_relative_transparency([[0.5] * 6, [0.4] * 6], ONE)
    assert np.allclose(rel, 1.0)


def test_relative_cancels_catalog_offsets():
    # guide stars with wrong catalog magnitudes: constant per-camera offsets cancel against the reference
    offsets = np.array([0.8, 1.0, 1.25, 0.9, 1.1, 1.0])
    rel = E.gfa_relative_transparency([0.7 * offsets, 0.6 * offsets], offsets)
    assert np.allclose(rel, 1.0)


def test_relative_single_camera_drop():
    rel = E.gfa_relative_transparency([[1.0, 1.0, 1.0, 1.0, 1.0, 0.7]], ONE)
    assert np.allclose(rel[:5], 1.0) and abs(rel[5] - 0.7) < 1e-12
    # same drop seen relative to an offset reference
    ref = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.25])
    rel = E.gfa_relative_transparency([ref * [1, 1, 1, 1, 1, 0.7]], ref)
    assert abs(rel[5] - 0.7) < 1e-12


def test_relative_two_frame_average():
    rel = E.gfa_relative_transparency([[1.0] * 6, [1.0, 1.0, 1.0, 1.0, 1.0, 0.8]], ONE)
    assert abs(rel[5] - 0.9) < 1e-12


def test_relative_missing_camera():
    # a camera without a measurement (or without a reference) is NaN and does not enter the median
    rel = E.gfa_relative_transparency([[1.0, 1.0, nan, 1.0, 1.0, 0.8]], ONE)
    assert np.isnan(rel[2]) and abs(rel[5] - 0.8) < 1e-12
    rel = E.gfa_relative_transparency([[1.0, 1.0, 0.5, 1.0, 1.0, 0.8]], [1, 1, nan, 1, 1, 1])
    assert np.isnan(rel[2]) and abs(rel[5] - 0.8) < 1e-12
    # missing in one frame only: average of the frames that have it
    rel = E.gfa_relative_transparency([[1.0, 1.0, 0.9, 1.0, 1.0, 1.0], [1.0, 1.0, nan, 1.0, 1.0, 1.0]], ONE)
    assert abs(rel[2] - 0.9) < 1e-12


def test_relative_dark_frame_skipped():
    # a frame with almost no light gives no values (ratios of noise); the other frame is used
    rel = E.gfa_relative_transparency([[0.01, 0.005, 0.02, 0.01, 0.01, 0.04]], ONE)
    assert np.all(np.isnan(rel))
    rel = E.gfa_relative_transparency([[1.0, 1.0, 1.0, 1.0, 1.0, 0.8], [0.01, 0.005, 0.02, 0.01, 0.01, 0.04]], ONE)
    assert abs(rel[5] - 0.8) < 1e-12


def test_reference_ignores_dark_frame():
    # 378893 (2026-12-14): the first guide frame had ~0.01 in all cameras; it must not enter the reference
    alg = _algorithm()
    names = [n.lower() for n in desietc.gfa.GFACamera.guide_names]
    alg._update_gfa_transp(np.array([0.012, 0.005, 0.004, 0.016, -0.01, 0.039]), 61390.25, 0)
    for fnum in range(1, 4):
        alg._update_gfa_transp(np.array([1.1, 1.12, 1.13, 1.12, 1.09, 1.12]), 61390.25, fnum)
    assert all(alg.gfa_transp[f'rel_{n}'] == 1.0 for n in names)


def test_relative_too_few_cameras():
    rel = E.gfa_relative_transparency([[1.0, 0.8, 1.0, nan, nan, nan]], ONE)
    assert np.all(np.isnan(rel))


def _algorithm():
    # Only the attributes used by _update_gfa_transp (avoids loading the calibrations).
    alg = object.__new__(E.ETCAlgorithm)
    alg.exptag = '00378868'
    alg.transp_obs = 0.9
    alg.gfa_transp = None
    alg.ngfa = len(desietc.gfa.GFACamera.guide_names)
    alg._reset_gfa_transp()
    return alg


def test_published_dict():
    alg = _algorithm()
    names = [n.lower() for n in desietc.gfa.GFACamera.guide_names]
    # raw values offset by catalog errors (camera 5 reads 25% high); camera 2 missing in frame 0
    raw = np.array([1.0, 1.0, 0.9, 1.0, 1.0, 1.25])
    frames = [raw * [1, 1, nan, 1, 1, 1], raw, raw, raw]
    for fnum, t in enumerate(frames):
        alg._update_gfa_transp(t, 61390.25 + 1e-4 * fnum, fnum)
        st = alg.gfa_transp
        if fnum < E.ETCAlgorithm.GFA_REF_NFRAMES - 1:
            # no camera has a complete reference yet
            assert all(st[f'rel_{n}'] is None for n in names) and st['rel_min'] is None
    # frame 3: cameras 0,1,3,4,5 have 3 reference frames, camera 2 only 3 (frames 1-3) -> all complete
    assert st['expid'] == 378868 and st['frame'] == 3 and st['ncam'] == 6
    assert st['transp'] == 0.9
    assert st[f'transp_{names[5]}'] == 1.25 and st[f'transp_{names[2]}'] == 0.9
    assert all(st[f'rel_{n}'] == 1.0 for n in names)
    # camera 5 vignetted: drops to 70% of its own start value while clouds take 10% from all
    alg._update_gfa_transp(0.9 * raw * [1, 1, 1, 1, 1, 0.7], 61390.2504, 4)
    st = alg.gfa_transp
    assert st[f'rel_{names[5]}'] == 0.85          # 2-frame average of 1.0 and 0.7
    assert st['rel_min'] == 0.85 and st['rel_min_gfa'] == int(names[5].replace('guide', ''))
    alg._update_gfa_transp(0.9 * raw * [1, 1, 1, 1, 1, 0.7], 61390.2505, 5)
    assert alg.gfa_transp[f'rel_{names[5]}'] == 0.7
    assert alg.gfa_transp[f'rel_{names[0]}'] == 1.0
    # keys are plain DB column names, values are JSON/SV friendly python types
    assert all(k.replace('_', '').isalnum() and k == k.lower() for k in st)
    json.dumps(st)
    # a new acquisition starts a new reference
    alg._reset_gfa_transp()
    alg._update_gfa_transp(raw, 61390.26, 0)
    assert alg.gfa_transp[f'rel_{names[5]}'] is None


def test_published_dict_no_relative():
    alg = _algorithm()
    for fnum in range(4):
        alg._update_gfa_transp(np.array([1.0, nan, nan, nan, nan, 0.5]), 61390.25, fnum)
    st = alg.gfa_transp
    assert st['ncam'] == 2 and st['rel_min'] is None and st['rel_min_gfa'] is None
    assert all(st[k] is None for k in st if k.startswith('rel_'))
