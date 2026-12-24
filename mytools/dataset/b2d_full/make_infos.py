"""Build Bench2Drive info pkl for the downloaded Bench2Drive-Full repair clips.

Reuses preprocess()/generate_infos() of Bench2DriveZoo/mmcv/datasets/prepare_B2D.py
unchanged (that file is synced code); only its module globals are redirected.

  python mytools/dataset/b2d_full/make_infos.py --split repair
  -> Bench2DriveZoo/data/infos/b2d_infos_full_repair_132clips.pkl

  python mytools/dataset/b2d_full/make_infos.py --split selection
  -> Bench2DriveZoo/data/infos/b2d_infos_full_selection_44clips.pkl

Afterwards the depth images are only needed again to rebuild the infos:
  python mytools/dataset/b2d_full/make_infos.py --split repair --drop_depth
  python mytools/dataset/b2d_full/make_infos.py --split selection --drop_depth
"""
import argparse
import csv
import glob
import importlib.util
import os
import pickle
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ZOO = os.path.abspath(os.path.join(HERE, '../../../Bench2DriveZoo'))
DATAROOT = os.path.join(ZOO, 'data/bench2drive')
SUBDIR = 'full_v1'


def load_prepare():
    ds_dir = os.path.join(ZOO, 'mmcv/datasets')
    sys.path.insert(0, ds_dir)  # for "from vis_utils import ..."
    spec = importlib.util.spec_from_file_location('prepare_B2D', os.path.join(ds_dir, 'prepare_B2D.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=('repair', 'selection'), default='repair')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--drop_depth', action='store_true',
                    help='only delete camera/depth_* of the selected clips (infos must exist)')
    args = ap.parse_args()

    csv_path = os.path.join(HERE, f'full_{args.split}_clips.csv')
    rows = list(csv.DictReader(open(csv_path)))
    clips = [r['clip'] for r in rows]
    missing = [c for c in clips if not os.path.isfile(os.path.join(DATAROOT, SUBDIR, c, '.complete'))]
    tag = f'full_{args.split}_{len(clips)}clips'
    out_dir = os.path.join(ZOO, 'data/infos')
    out_pkl = os.path.join(out_dir, f'b2d_infos_{tag}.pkl')

    if args.drop_depth:
        if not os.path.isfile(out_pkl):
            sys.exit(f'{out_pkl} not found; build the infos first')
        n = 0
        for c in clips:
            for d in glob.glob(os.path.join(DATAROOT, SUBDIR, c, 'camera', 'depth_*')):
                shutil.rmtree(d)
                n += 1
        print(f'removed {n} depth folders')
        return

    if missing:
        sys.exit(f'{len(missing)} clips not downloaded yet, e.g. {missing[:3]}')

    # Frames of clips already in another b2d_infos_full_*.pkl are reused: preprocess() is
    # per clip, and the depth images it needs are deleted once a clip's infos exist.
    known = {}
    for old in sorted(glob.glob(os.path.join(out_dir, 'b2d_infos_full_*.pkl'))):
        if old == out_pkl:
            continue
        frames = {}
        for f in pickle.load(open(old, 'rb')):
            frames.setdefault(f['folder'].split('/')[-1], []).append(f)
        for c, fs in frames.items():
            if c in clips and c not in known:   # first pkl that has the clip wins
                known[c] = fs
    todo = [c for c in clips if c not in known]
    no_depth = [c for c in todo if not os.path.isdir(os.path.join(DATAROOT, SUBDIR, c, 'camera', 'depth_front'))]
    if no_depth:
        sys.exit(f'{len(no_depth)} clips have neither infos nor depth images, e.g. {no_depth[:3]}')
    print(f'{len(clips) - len(todo)} clips reused from existing infos, {len(todo)} to process')

    new = {}
    if todo:
        p = load_prepare()
        p.DATAROOT = DATAROOT
        p.OUT_DIR = out_dir
        p.process_list = []
        part = f'{tag}_part'
        p.generate_infos([f'{SUBDIR}/{c}' for c in todo], min(args.workers, len(todo)), part, f'tmp_{tag}')
        shutil.rmtree(os.path.join(out_dir, f'tmp_{tag}'), ignore_errors=True)
        part_pkl = os.path.join(out_dir, f'b2d_infos_{part}.pkl')
        for f in pickle.load(open(part_pkl, 'rb')):
            new.setdefault(f['folder'].split('/')[-1], []).append(f)
        os.remove(part_pkl)

    infos = [f for c in clips for f in (known[c] if c in known else new.get(c, []))]
    empty = [c for c in clips if not (c in known or new.get(c))]
    if empty:
        sys.exit(f'no frames for {len(empty)} clips, e.g. {empty[:3]}; nothing written')
    pickle.dump(infos, open(out_pkl, 'wb'))
    print(f'{len(clips)} clips, {len(infos)} frames -> {out_pkl}')


if __name__ == '__main__':
    main()
