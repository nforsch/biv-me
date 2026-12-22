from types import SimpleNamespace

import numpy as np
from loguru import logger

from bivme.fitting.GPDataSet import GPDataSet
from bivme.fitting.surface_enum import ContourType
from bivme.preprocessing.dicom.src.guidepointprocessing import remove_misplaced_contours

SAX, LAX = 1, 2  # slice ids


def make_dataset(lax_points):
    """Landmarks and a SAX contour spanning 0-100 mm on each axis (so 'outside' starts at 150 mm), then one LAX slice."""
    sax = [([i, i, i], ContourType.SAX_LV_ENDOCARDIAL, SAX) for i in range(0, 101, 10)]
    landmarks = [([50, 50, 50], t, LAX) for t in (ContourType.MITRAL_VALVE, ContourType.TRICUSPID_VALVE, ContourType.APEX_POINT)]
    rows = landmarks + sax + [(xyz, t, LAX) for xyz, t in lax_points]
    dataset = SimpleNamespace(points_coordinates=np.array([r[0] for r in rows], dtype=float),
                              contour_type=np.array([r[1] for r in rows]), slice_number=np.array([r[2] for r in rows]),
                              weights=np.ones(len(rows)))
    dataset.remove_data_points = lambda idx: GPDataSet.remove_data_points(dataset, idx)
    return dataset


def test_atrial_points_outside_the_roi_remove_nothing():
    dataset = make_dataset([([200, 200, 200], ContourType.LAX_LA)] * 5)
    n = len(dataset.contour_type)
    remove_misplaced_contours(dataset, logger, 0)
    assert len(dataset.contour_type) == n


def test_stray_point_is_removed_from_its_own_slice_only():
    dataset = make_dataset([([60, 60, 60], ContourType.LAX_LV_ENDOCARDIAL)] * 3 + [([200, 200, 200], ContourType.LAX_LV_ENDOCARDIAL)])
    n = len(dataset.contour_type)
    remove_misplaced_contours(dataset, logger, 0)
    assert len(dataset.contour_type) == n - 1
    assert dataset.points_coordinates.max() == 100  # the stray point is the one that went
    assert (dataset.slice_number == SAX).sum() == 11
