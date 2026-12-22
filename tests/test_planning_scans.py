from types import SimpleNamespace

import pandas as pd
from loguru import logger

from bivme.preprocessing.dicom.select_views import handle_duplicates
from bivme.preprocessing.dicom.src.utils import main_stack

FLAT, TILTED = [1, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0.98, 0.17]
STACK = {s: ([5, 3, 8 * s], FLAT, 39) for s in range(1, 9)}
STACK[4] = ([5, 3, 32], FLAT, 38) # a real slice, one frame short
PLANNING = {101: ([5, 3, 40], FLAT, 27), # same location as slice 5, other frame count
            102: ([5, 3, 27], FLAT, 39), # between two slices
            103: ([5, 3, 48], TILTED, 39)}


def test_main_stack_leaves_out_planning_scans():
    assert main_stack(STACK | PLANNING) == set(STACK)


def test_planning_scan_does_not_replace_the_stack_slice_at_its_location():
    slices = STACK | PLANNING
    df = pd.DataFrame([[s, p, o, n, float(p[2])] for s, (p, o, n) in slices.items()],
                      columns=['Series Number', 'Image Position Patient', 'Image Orientation Patient', 'Frames Per Slice', 'Slice Location'])
    views = pd.DataFrame({'Series Number': list(slices), 'Predicted View': 'SAX',
                          'Confidence': [0.99 if s in PLANNING else 0.7 for s in slices]}) # planning scans look better
    views, excluded = handle_duplicates(views, SimpleNamespace(df=df), logger)
    assert set(views[views['Predicted View'] == 'SAX']['Series Number']) == set(STACK)
    assert set(excluded['Excluded Series']) == set(PLANNING)
