"""Full biv-me pipeline (preprocessing + fitting) on MAD_OUS_sorted, with 3D or 2D nnU-Net segmentation.

    .venv/bin/python -m bivme.run_MAD_OUS 3d            # native nnU-Net 3D models (Python API)
    .venv/bin/python -m bivme.run_MAD_OUS 2d            # nnU-Net 2D models via nnUNetv2_predict_from_modelfolder
    .venv/bin/python -m bivme.run_MAD_OUS 2d -case 102  # one case
    .venv/bin/python -m bivme.run_MAD_OUS 3d -exclude 19 203 302 -shift average_all_frames

Run either first: view predictions land in <out>/states and the second run reuses them.
biv-me reads <out>/source/<ID> -> <data>/<ID>/cine. Per-run folders: <out>/{processing,guidepoints,fitted-models}_<seg>. Summaries in <out>:
biv-me_MAD_OUS_<seg>.md/.csv per run and biv-me_MAD_OUS_compare.md with both runs side by side.
Re-running resumes: finished cases are kept, crashed cases are re-run.
Storage: only ED and ES are plotted. ES is plotted at the -es sheet frame (0-based 4ch frame, rescaled to biv-me frames)
and at the smallest LV volume; both are in the summary (es_frame, es_frame_min_volume). LV/RV volumes go to fitted-models_<seg>/<ID>/lvrv_volumes.csv, and each case's
DICOM copies / view-classification images / NIfTI inputs are deleted once it is done.
"""
import argparse
from pathlib import Path

import pandas as pd
import tomli

from bivme.batch import run_batch

HERE = Path(__file__).resolve().parent
DATA = Path.home() / 'RAW_DATA/ProCardio/MAD/data_raw/MAD_OUS_sorted'
OUT = Path.home() / 'RAW_DATA/ProCardio/MAD/data_processed/biv-me'
ES_SHEET = DATA / 'MAD_OUS_frames-es.xlsx'


def read_es_frames(path):
    """{patient: ES} from the sheet; read every run so added rows are picked up. Missing ES -> smallest LV volume."""
    if not path.exists():
        return {}
    df = pd.read_excel(path, dtype={'patient_id': str}).dropna(subset=['es_frame'])
    return {p.strip(): int(es) for p, es in zip(df['patient_id'], df['es_frame'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('seg', choices=['3d', '2d'])
    parser.add_argument('-case', default=None, help='Only run this case')
    parser.add_argument('-data', type=Path, default=DATA)
    parser.add_argument('-out', type=Path, default=OUT)
    parser.add_argument('-workers', type=int, default=None, help='Override [multiprocessing] workers')
    parser.add_argument('-es', type=Path, default=ES_SHEET, help='Spreadsheet with patient_id, es_frame (0-based, 4ch LAX frame)')
    parser.add_argument('-exclude', nargs='+', default=[], metavar='ID', help='Cases to leave out')
    parser.add_argument('-shift', choices=['derived_from_ed', 'average_all_frames', 'none'], default=None,
                        help='Override [breathhold_correction] shifting')
    args = parser.parse_args()

    # MAD_OUS has no SeriesDescription tags, so biv-me cannot filter non-cines by name: give it only <ID>/cine
    source = args.out / 'source'
    source.mkdir(parents=True, exist_ok=True)
    for cine in sorted(args.data.glob('*/cine')):
        link = source / cine.parent.name
        if not link.exists():
            link.symlink_to(cine, target_is_directory=True)

    with open(HERE / 'configs/config.toml', 'rb') as fp:
        config = tomli.load(fp)
    config['input_pp'].update(source=str(source), batch_ID='MAD_OUS', processing=str(args.out / 'processing'),
                              states=str(args.out / 'states'))
    config['output_pp']['output_directory'] = str(args.out / 'guidepoints')
    config['output_fitting']['output_directory'] = str(args.out / 'fitted-models')
    config['view-selection']['option'] = 'default'  # first run classifies; the batch switches to 'load' once states exist
    config.setdefault('batch', {})['ignore_missing'] = ['RVOT', 'PULMONARY_VALVE']  # MAD_OUS has no RVOT series
    # storage: plots of all frames with images took ~2-4 GB per case; plot ED + ES only and drop working copies
    config['batch'].update(plot_ed_es=True, cleanup_processing=True, es_frames=read_es_frames(args.es))
    if args.shift:
        config['breathhold_correction']['shifting'] = args.shift
    if args.workers:
        config['multiprocessing']['workers'] = args.workers

    run_batch(config, args.seg, args.case, summary_dir=args.out, exclude=args.exclude)


if __name__ == '__main__':  # required: nnU-Net workers re-import this module on macOS (spawn)
    main()
