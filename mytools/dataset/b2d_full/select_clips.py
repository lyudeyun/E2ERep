"""Select Bench2Drive-Full clips for repair and model selection.

Rules:
  * one scenario type = clip-name prefix before "_Town"; NoScenario is dropped;
  * clips recorded on the Bench2Drive220 evaluation routes are dropped
    (eval_overlap.json, same route id + town);
  * clips that are also in Bench2Drive-base (950 train + 50 val) are dropped;
  * per type, a fixed-seed random order, re-ranked greedily so that each next
    clip comes from a town not used yet for that type when possible;
  * the first three clips of every type form the repair/fit set, and the fourth
    forms the model-selection set. The ranking is nested, so the downloaded
    one-per-type pilot remains a subset of the repair set.

Outputs, both with columns rank,scenario,clip,town,size_bytes:
  * full_repair_clips.csv: 3 clips x 44 scenario types = 132 clips;
  * full_selection_clips.csv: 1 clip x 44 scenario types = 44 clips.
"""
import argparse
import csv
import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', default=os.path.join(HERE, 'full_files.json'))
    ap.add_argument('--overlap', default=os.path.join(HERE, 'eval_overlap.json'))
    ap.add_argument('--base_dir', default=os.path.join(
        HERE, '../../../Bench2DriveZoo/data/bench2drive/v1'))
    ap.add_argument('--repair_per_type', type=int, default=3)
    ap.add_argument('--selection_per_type', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--repair_out', default=os.path.join(HERE, 'full_repair_clips.csv'))
    ap.add_argument('--selection_out', default=os.path.join(HERE, 'full_selection_clips.csv'))
    args = ap.parse_args()

    if args.repair_per_type < 1 or args.selection_per_type < 1:
        ap.error('--repair_per_type and --selection_per_type must both be positive')

    files = json.load(open(args.files))          # clip -> tar.gz size
    overlap = set(json.load(open(args.overlap)))
    base = set(os.listdir(args.base_dir)) if os.path.isdir(args.base_dir) else set()

    by_type = defaultdict(list)
    for clip in sorted(files):
        if clip in overlap or clip in base:
            continue
        scen = clip.split('_Town')[0]
        if scen == 'NoScenario':
            continue
        by_type[scen].append(clip)

    rows = []
    total_per_type = args.repair_per_type + args.selection_per_type
    for scen in sorted(by_type):
        rng = random.Random(f'{args.seed}-{scen}')
        pool = by_type[scen][:]
        rng.shuffle(pool)
        picked, towns = [], set()
        while pool and len(picked) < total_per_type:
            nxt = next((c for c in pool if c.split('_')[1] not in towns), pool[0])
            pool.remove(nxt)
            picked.append(nxt)
            towns.add(nxt.split('_')[1])
        if len(picked) != total_per_type:
            raise RuntimeError(
                f'{scen} has only {len(picked)} eligible clips; need {total_per_type}')
        for r, clip in enumerate(picked, 1):
            rows.append(dict(rank=r, scenario=scen, clip=clip,
                             town=clip.split('_')[1], size_bytes=files[clip]))

    repair = [r for r in rows if int(r['rank']) <= args.repair_per_type]
    selection = [r for r in rows if int(r['rank']) > args.repair_per_type]

    def write_rows(path, selected):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(
                f, fieldnames=['rank', 'scenario', 'clip', 'town', 'size_bytes'])
            w.writeheader()
            w.writerows(selected)

    write_rows(args.repair_out, repair)
    write_rows(args.selection_out, selection)

    print(f'{len(by_type)} scenario types')
    for name, selected, path in (
            ('repair', repair, args.repair_out),
            ('selection', selection, args.selection_out)):
        print(f'  {name}: {len(selected)} clips, '
              f'{sum(int(r["size_bytes"]) for r in selected) / 1e9:.1f} GB of tar.gz '
              f'-> {path}')


if __name__ == '__main__':
    main()
