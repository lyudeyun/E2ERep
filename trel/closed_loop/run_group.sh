#!/bin/bash
# Run one group of Bench2Drive220 routes through leaderboard/scripts/run_closed_loop_eval.sh (which
# restarts the evaluator after a CARLA crash and resumes from the checkpoint).
#
# usage: run_group.sh <out_dir> <k> [agent.py] [config+checkpoint]
#   <out_dir>/group<k>.txt   comma-separated route ids of this group
#   <out_dir>/g<k>/          results: result.json (leaderboard checkpoint), route folders, run.log
# CARLA port 2400+200s, traffic-manager port 8400+200s, GPU 0, with the port slot s=$PORT_SLOT (default k), so
# that groups of different runs with the same k can run side by side. Defaults: VAD GPU agent with the
# original VAD-base checkpoint.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate b2d_zoo
REPO=$HOME/git/E2ERep
OUT=$(cd "$1" && pwd); K=$2; S=${PORT_SLOT:-$K}
AGENT=${3:-$REPO/Bench2DriveZoo/team_code/vad_b2d_agent_gpu.py}
CONFIG=${4:-Bench2DriveZoo/adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py+Bench2DriveZoo/ckpts/vad_b2d_base.pth}
export CARLA_ROOT=$REPO/Bench2DriveZoo/carla
# end a route after 30 s of standing still without a traffic reason (see README); EARLY_STOP_STILL_S=0: full run
export EARLY_STOP_STILL_S=${EARLY_STOP_STILL_S-30}
# keep only rgb_front by default (skips other 5 RGB + BEV views, saving ~85% space); set SAVE_IMAGES=all or 0 to override
export SAVE_IMAGES=${SAVE_IMAGES-front}
mkdir -p $OUT/g$K; cd $REPO
# the group's routes, in the order of bench2drive220.xml
python - $OUT/group$K.txt $OUT/group$K.xml <<'PY'
import sys
import xml.etree.ElementTree as ET
ids = set(open(sys.argv[1]).read().strip().split(','))
tree = ET.parse('leaderboard/data/bench2drive220.xml')
root = tree.getroot()
for r in [r for r in root if r.get('id') not in ids]:
    root.remove(r)
tree.write(sys.argv[2], encoding='utf-8', xml_declaration=True)
PY
bash leaderboard/scripts/run_closed_loop_eval.sh $((2400 + 200 * S)) $((8400 + 200 * S)) True $OUT/group$K.xml \
  $AGENT $CONFIG+g$K $OUT/g$K/result.json $OUT/g$K only_traj 0 >> $OUT/g$K/run.log 2>&1
