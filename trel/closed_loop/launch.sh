#!/bin/bash
# Resume-safe closed-loop evaluation of one VAD-base or UniAD-base model on Bench2Drive220 or on one batch of it.
#
# usage: launch.sh <patch.pt | orig> <out_dir> <all | batch1..batch5 | routes:<id>,<id>,...> [VAD | UniAD]
#   <patch.pt>  repair patch against the original checkpoint in Bench2DriveZoo/ckpts (repair_common/ckpt_patch.py);
#               the full checkpoint is built in <out_dir> and deleted once the run has finished
#   orig        the original checkpoint
#   all         the 220 routes, round-robin in the order of bench2drive220.xml into 4 groups of 55 run side by
#               side (groups k=0..3, port slots 0..3)
#   batch<b>    the 44 routes of batch b of leaderboard/data/bench2drive220_batches.json (one route per scenario
#               type; FailMatch/make_route_subset.py), as one group k=0 on port slot $PORT_SLOT (default 0)
#   routes:...  the given routes of Bench2Drive220, as one group k=0 on port slot $PORT_SLOT (e.g. a full run,
#               EARLY_STOP_STILL_S=0, of the routes that the 30 s rule cut)
# EARLY_STOP_STILL_S (default 30; 0 = full run) and EVALUATOR (e.g. trel/closed_loop/shadow_route.py) are passed on.
# Rerunning with the same arguments resumes; route groups that already exist are never changed.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${1:?usage: launch.sh <patch.pt | orig> <out_dir> <all | batch1..batch5>}"
OUT="${2:?missing out_dir}"
ROUTES="${3:?missing route set: all or batch1..batch5}"
case "${4:-VAD}" in
  VAD)   ORIG=vad_b2d_base.pth;   AGENT=vad_b2d_agent_gpu.py;   CFG=vad/configs/VAD/VAD_base_e2e_b2d.py ;;
  UniAD) ORIG=uniad_base_b2d.pth; AGENT=uniad_b2d_agent_gpu.py; CFG=uniad/configs/stage2_e2e/base_e2e_b2d.py ;;
  *) echo "model must be VAD or UniAD" >&2; exit 2 ;;
esac
if [[ "$ROUTES" != all && ! "$ROUTES" =~ ^batch[1-5]$ && ! "$ROUTES" =~ ^routes:[0-9]+(,[0-9]+)*$ ]]; then
  echo "route set must be all, batch1..batch5 or routes:<id>,<id>,..." >&2
  exit 2
fi
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"

set +u  # conda's CUDA activation script reads optional unset variables
source /home/deyun/miniconda3/etc/profile.d/conda.sh
conda activate b2d_zoo
set -u

if [[ "$MODEL" == orig ]]; then
  CKPT="$REPO/Bench2DriveZoo/ckpts/$ORIG"
else
  [[ -f "$MODEL" ]] || { echo "missing repair patch: $MODEL" >&2; exit 1; }
  CKPT="$OUT/$(basename "$MODEL" .patch.pt).pth"
  # a run belongs to one patch: refuse to resume it with another one, and never reuse a checkpoint of unknown origin
  SHA=$(sha256sum "$MODEL" | cut -d' ' -f1)
  if [[ -f "$OUT/patch.sha256" && "$(cat "$OUT/patch.sha256")" != "$SHA" ]]; then
    echo "$OUT holds a run of another model than $MODEL" >&2; exit 1
  elif [[ ! -f "$OUT/patch.sha256" ]] && compgen -G "$OUT/g*/result.json" >/dev/null; then
    echo "$OUT holds a run whose model is unknown (no patch.sha256); use another folder" >&2; exit 1
  fi
  [[ -f "$OUT/patch.sha256" && -s "$CKPT" ]] || python "$REPO/repair_common/ckpt_patch.py" "$MODEL" "$CKPT"
  echo "$SHA" > "$OUT/patch.sha256"
fi

# route groups: comma-separated ids in <out_dir>/group<k>.txt
python - "$REPO/leaderboard/data/bench2drive220.xml" "$REPO/leaderboard/data/bench2drive220_batches.json" \
  "$OUT" "$ROUTES" <<'PY'
import json
import pathlib
import sys
import xml.etree.ElementTree as ET

routes = [r.get('id') for r in ET.parse(sys.argv[1]).getroot()]
assert len(routes) == 220
out, which = pathlib.Path(sys.argv[3]), sys.argv[4]
if which == 'all':
    groups = [routes[k::4] for k in range(4)]
elif which.startswith('routes:'):
    ids = which[len('routes:'):].split(',')
    assert set(ids) <= set(routes), f'unknown routes: {set(ids) - set(routes)}'
    groups = [[r for r in routes if r in ids]]
else:
    batch = set(json.load(open(sys.argv[2]))['batches'][int(which[len('batch'):]) - 1])
    groups = [[r for r in routes if r in batch]]
    assert len(groups[0]) == 44
for k, ids in enumerate(groups):
    path = out / f'group{k}.txt'
    if path.exists() and path.read_text().strip() != ','.join(ids):
        raise SystemExit(f'refusing to change existing route group: {path}')
    path.write_text(','.join(ids) + '\n')
PY

export EARLY_STOP_STILL_S=${EARLY_STOP_STILL_S-30}
AGENT="$REPO/Bench2DriveZoo/team_code/$AGENT"
CONFIG="Bench2DriveZoo/adzoo/$CFG+$CKPT"
if [[ "$ROUTES" == all ]]; then GROUPS_=(0 1 2 3); else GROUPS_=(0); fi
pids=()
for k in "${GROUPS_[@]}"; do
  if [[ "$ROUTES" == all ]]; then slot=$k; else slot=${PORT_SLOT:-0}; fi
  PORT_SLOT=$slot bash "$REPO/trel/closed_loop/run_group.sh" "$OUT" "$k" "$AGENT" "$CONFIG" \
    >"$OUT/launcher_g${k}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "group ${GROUPS_[$i]} launcher failed; inspect $OUT/launcher_g${GROUPS_[$i]}.log" >&2
    failed=1
  fi
done

# finished = every group's leaderboard checkpoint reports all its routes done
done_all=$(PYTHONPATH="$REPO/leaderboard" python - "$OUT" "${GROUPS_[@]}" <<'PY'
import json, sys
from leaderboard.utils.checkpoint_tools import not_driven
ok = True
for k in sys.argv[2:]:
    try:
        d = json.load(open(f'{sys.argv[1]}/g{k}/result.json'))
        n, total = d['_checkpoint']['progress']
        recs = d['_checkpoint']['records']
        ok &= n == total and len(recs) == total
        ok &= not any(not_driven(r['status']) for r in recs)
    except Exception:
        ok = False
print(int(ok))
PY
)
if [[ "$done_all" == 1 && "$MODEL" != orig ]]; then
  rm -f "$CKPT"  # the patch is the record of the repaired model
fi
[[ "$done_all" == 1 ]] || failed=1
exit "$failed"
