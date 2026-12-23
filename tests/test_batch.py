import os
import numpy as np
import pandas as pd

import pytest

from bivme import batch
from bivme.batch import (view_qc, guidepoint_qc, fitting_qc, segmentation_qc, assess, write_compare, pick_es,
                         ed_es_rmse, rmse_summary, BATCH_DEFAULTS)
from bivme.preprocessing.dicom.segment_views import summarise_probabilities

DEMO = os.path.join(os.path.dirname(__file__), '..', 'demo')


def test_qc_and_status(tmp_path):
    views = view_qc(os.path.join(DEMO, 'states', 'example', 'patient1', 'analyst1', 'view_predictions.csv'), 0.66)
    assert views['view_series_n'] > 0 and 'SAX' in views['view_conf_min']

    gps = guidepoint_qc(os.path.join(DEMO, 'guidepoints', 'example', 'patient1'))
    assert gps['gp_frames'] > 0 and gps['valves_missing'] == ''

    res = tmp_path / 'residuals.txt'
    res.write_text('Frame,Residual\n0,1.0\n1,1.0\n2,5.0\n3,-1\n')
    fit = fitting_qc(res, 1.2)
    assert fit == {'fit_frames_failed': 1, 'fit_residual_mean': 2.333, 'fit_residual_max': 5.0, 'fit_frames_high': 1}

    row = assess({**views, **gps, **fit}, BATCH_DEFAULTS)
    assert row['status'] == 'WARN' and 'high-residual' in row['notes']
    assert assess({**views, **gps}, BATCH_DEFAULTS)['status'] == 'FAIL'  # no fit -> FAIL


def test_segmentation_confidence(tmp_path):
    probs = np.zeros((2, 1, 2, 2), dtype=np.float32)  # 2 classes, 4 voxels
    probs[1] = [[[0.9, 0.55], [0.1, 0.2]]]  # two foreground voxels: 0.9 and 0.55
    probs[0] = 1 - probs[1]
    np.savez_compressed(tmp_path / 'SAX_3d_1.npz', probabilities=probs)
    rows = summarise_probabilities(str(tmp_path), 'SAX')
    assert len(rows) == 1 and rows[0]['Foreground voxels'] == 2
    assert np.isclose(rows[0]['Mean confidence'], 0.725) and rows[0]['Uncertain fraction'] == 0.5
    assert not list(tmp_path.glob('*.npz'))  # deleted after use

    pd.DataFrame(rows).to_csv(tmp_path / 'seg.csv', index=False)
    assert segmentation_qc(tmp_path / 'seg.csv', 0.85)['seg_low_views'] == 'SAX'


def test_compare_3d_vs_2d(tmp_path):
    pd.DataFrame({'patient': ['007', '12'], 'status': ['OK', 'WARN'], 'fit_residual_mean': [1.1, 2.0]}).to_csv(tmp_path / 'biv-me_b_3d.csv', index=False)
    write_compare(tmp_path, 'b')  # only 3D done so far
    assert 'Status 2D' not in (tmp_path / 'biv-me_b_compare.md').read_text()

    pd.DataFrame({'patient': ['007'], 'status': ['OK'], 'notes': ['']}).to_csv(tmp_path / 'biv-me_b_2d.csv', index=False)
    write_compare(tmp_path, 'b')
    md = (tmp_path / 'biv-me_b_compare.md').read_text()
    assert '| Patient | Status 3D | Status 2D |' in md and 'OK in both: 1' in md
    assert '| 007 | OK | OK | 1.1 |' in md and '| 12 | WARN |  | 2.0 |' in md  # leading zero kept, 2D pending


def test_tightened_rules():
    cfg = {**BATCH_DEFAULTS, 'ignore_missing': ['RVOT', 'PULMONARY_VALVE']}
    base = {'view_series_n': 14, 'gp_frames': 30, 'fit_residual_mean': 1.8, 'crashed': False}
    # missing RVOT/PV ignored; 0.43 view conf no longer flagged, 0.05 is
    row = assess({**base, 'views_missing': 'RVOT', 'valves_missing': 'PULMONARY_VALVE', 'view_low_conf': 'SAX#23 0.43'}, cfg)
    assert row['status'] == 'OK', row['notes']
    row = assess({**base, 'view_low_conf': 'SAX#23 0.43, 4ch#18 0.05'}, cfg)
    assert row['status'] == 'WARN' and row['notes'] == 'low view confidence (<0.3): 4ch#18 0.05'
    assert assess({**base, 'views_missing': 'SAX RVOT'}, cfg)['notes'] == 'no SAX view'
    # rows read back from a summary CSV: NaN means empty; crashed rows keep their exception note
    loaded = {**base, 'views_missing': np.nan, 'seg_low_views': np.nan, 'status': 'WARN', 'notes': 'old'}
    assert assess(loaded, cfg)['status'] == 'OK'
    crashed = {'patient': '5', 'status': 'FAIL', 'crashed': np.True_, 'notes': 'RuntimeError: boom'}
    assert assess(crashed, cfg)['notes'] == 'RuntimeError: boom'


def test_ed_es_rmse(tmp_path):
    res = tmp_path / 'residuals.txt'
    res.write_text('Frame,Residual\n0,1.5\n1,1.2\n2,-1\n')
    assert ed_es_rmse(res, 0, 1) == {'fit_rmse_ed': 1.5, 'fit_rmse_es': 1.2}
    out = ed_es_rmse(res, 0, 2)  # failed ES frame, and a frame not in the file
    assert np.isnan(out['fit_rmse_es']) and np.isnan(ed_es_rmse(res, 9, 1)['fit_rmse_ed'])

    df = pd.DataFrame({'fit_rmse_ed': [1.0, 2.0, 3.0, np.nan], 'fit_rmse_es': [1.0, 1.0, 1.0, 1.0]})
    assert rmse_summary(df) == 'Fit RMSE median [IQR]: ED 2.00 [1.50–2.50] mm (n=3), ES 1.00 [1.00–1.00] mm (n=4)'
    assert rmse_summary(pd.DataFrame({'status': ['OK']})) == ''


def test_pick_es():
    lv = pd.Series([150, 120, 90, 80, 85, 140], index=range(6))
    assert pick_es(9, 60, 30, lv) == (18, 'sheet')  # 4ch has half the phases of biv-me (case 1)
    assert pick_es(10, 30, 30, lv) == (10, 'sheet')
    assert pick_es(29, 59, 30, lv) == (57, 'sheet')
    assert pick_es(30, 30, 30, lv) == (29, 'sheet')  # clamped to the last frame
    assert pick_es(None, 6, 30, lv) == (3, 'volume')  # not in the sheet
    assert pick_es(9, 6, None, lv) == (3, 'volume')  # no 4ch to rescale from


@pytest.mark.parametrize('sheet, plotted', [({'7': 1}, [0, 1, 2]), ({'7': 2}, [0, 2]), ({}, [0, 2])])
def test_es_is_plotted_at_the_sheet_frame_and_at_the_smallest_volume(tmp_path, monkeypatch, sheet, plotted):
    model_dir = tmp_path / '7'
    model_dir.mkdir()
    for f in range(4):
        (model_dir / f'7_model_frame_{f:03}.txt').touch()
    (model_dir / 'residuals.txt').write_text('Frame,Residual\n0,1.5\n1,1.2\n2,1.8\n3,1.1\n')
    views = tmp_path / 'view_predictions.csv'
    views.write_text('Predicted View,Frames Per Slice\n4ch,4\n')
    volumes = {0: 150, 1: 90, 2: 80, 3: 120}

    def find_volume(case, model_file, out, *_):
        f = int(model_file.stem[-3:])
        with open(out, 'a') as fp:
            fp.write(f'{case},{f},{volumes[f]},,,,,\n')
    monkeypatch.setattr(batch, 'find_volume', find_volume)
    calls = []
    monkeypatch.setattr(batch, 'generate_html', lambda case, frames_to_fit, **_: calls.append(frames_to_fit))

    config = {'output_fitting': {'output_directory': str(tmp_path)}, 'breathhold_correction': {'ed_frame': 0},
              'plotting': {'include_images': False}, 'multiprocessing': {'workers': 1}}
    row = {}
    batch.plot_ed_es('7', row, config, {'es_frames': sheet}, views)
    assert calls == [plotted]
    assert (row['es_frame_min_volume'], row['lv_esv_min_volume'], row['fit_rmse_es_min_volume']) == (2, 80, 1.8)
    assert row['lv_esv'] == volumes[sheet.get('7', 2)]


def test_excluded_cases_are_not_run(tmp_path, monkeypatch):
    for case in ('1', '19', '2'):
        (tmp_path / 'source' / case).mkdir(parents=True)
    ran = []
    monkeypatch.setattr(batch, 'run_case', lambda case, *_: ran.append(case) or {'patient': case, 'status': 'OK', 'notes': ''})
    for name in ('misc', 'preprocessing', 'fitting'):
        monkeypatch.setattr(batch, f'validate_config_{name}', lambda *_: None)

    def config():
        return {'input_pp': {'source': str(tmp_path / 'source'), 'batch_ID': 'T', 'processing': str(tmp_path / 'p')},
                'output_pp': {'output_directory': str(tmp_path / 'g')}, 'output_fitting': {'output_directory': str(tmp_path / 'f')},
                'input_fitting': {}, 'breathhold_correction': {'ed_frame': 0},
                'view-selection': {'option': 'default', 'correct_mode': 'automatic'}}
    batch.run_batch(config(), summary_dir=tmp_path, exclude=['19'])
    assert ran == ['1', '2']
    with pytest.raises(ValueError, match='91'):
        batch.run_batch(config(), summary_dir=tmp_path, exclude=['91'])
