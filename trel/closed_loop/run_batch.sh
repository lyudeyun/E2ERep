#!/bin/bash
# Closed-loop runs of the original model (VAD-base; MODEL=UniAD: UniAD-base) and of every repaired model of the
# open-loop experiments on one batch of 44 routes (one route per scenario type,
# leaderboard/data/bench2drive220_batches.json), each model once.
# usage: run_batch.sh <b> [n_slots=4] [first_slot=4]
#   jobs: the original model, then run r of $RUNS (default 1..5) of every approach ($APPROACHES) in
#         trel/results/openloop/<approach>_vad_base (UniAD: <approach>_uniad_base or uniad/<approach>_uniad_base),
#         ordered by r, so that the first results cover all approaches. A run whose patch is the same as that of an
#         earlier run (a deterministic approach, e.g. DenseGR with the full batch; no reported approach) is left out.
#   out:  trel/results/closed_loop/<approach>_vad_base/seed<r>_batch<b>_gpu_still30
#         (orig_vad_base/run<k>_batch<b>_gpu_still30 for run k of $ORIG_RUNS (default 1) of the original model;
#         CARLA is not deterministic, so its runs differ). APPROACHES="" runs only the original model.
#   A run whose model already has a Bench2Drive220 run (seed<r>_bench2drive220_gpu_still30) is skipped; its
#   batch is a subset of that run. n_slots jobs run side by side, on port slots first_slot.. (run_group.sh).
# Rerunning resumes every unfinished job and skips finished ones; the log is trel/results/closed_loop/batch<b>.log
# (UniAD: batch<b>_uniad.log). The slots start $STAGGER_S seconds apart (default 60).
# Several instances may run at once on different port slots, e.g. APPROACHES="lgr_keep lora_keep" on slots 0-1. Their
# job lists may overlap: a job that another instance is running is skipped (<out>/.lock).
set -uo pipefail
REPO="/home/deyun/git/E2ERep"
B="${1:?usage: run_batch.sh <b> [n_slots] [first_slot]}"; NS="${2:-4}"; S0="${3:-4}"
[[ "$B" =~ ^[1-5]$ ]] || { echo "batch must be 1..5" >&2; exit 2; }
CL="$REPO/trel/results/closed_loop"; OL="$REPO/trel/results/openloop"
MODEL="${MODEL:-VAD}"; M="${MODEL,,}"; read -r -a RUNS <<< "${RUNS:-1 2 3 4 5}"
[[ "$M" == vad || "$M" == uniad ]] || { echo "MODEL must be VAD or UniAD" >&2; exit 2; }
LOG="$CL/batch$B.log"; [[ "$M" == vad ]] || LOG="$CL/batch${B}_$M.log"
# approach directories of the open-loop experiments; the search approaches return the best individual on the
# repair dataset (repair/repair_output), as reported in the paper. The keep-term variants (<approach>_keep) are
# left out for now; APPROACHES="e2erep_keep lgr_keep ..." runs them.
read -r -a APPROACHES <<< "${APPROACHES-e2erep randomrep lgr rgr lora densegr}"
read -r -a ORIG_RUNS <<< "${ORIG_RUNS:-1}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

main() {
  mkdir -p "$CL"
  local jobs=() r a p h; declare -A seen
  for r in "${ORIG_RUNS[@]}"; do jobs+=("orig|$CL/orig_${M}_base/run${r}_batch${B}_gpu_still30"); done
  for r in "${RUNS[@]}"; do
    for a in "${APPROACHES[@]}"; do
      p=$(ls "$OL"/{,uniad/}"${a}_${M}_base"/*_"$r"/repair/repair_output/"$MODEL"_repaired*.patch.pt 2>/dev/null)
      if [[ $(echo "$p" | grep -c .) -ne 1 ]]; then log "SKIP $a run $r: expected one patch, found: $p"; continue; fi
      h=$(python3 -c "import hashlib,sys,zipfile; z=zipfile.ZipFile(sys.argv[1]); \
print(hashlib.md5(b''.join(z.read(n) for n in sorted(z.namelist()) if '/data/' in n)).hexdigest())" "$p")
      if [[ -n "${seen[$a$h]:-}" ]]; then log "SKIP $a run $r: same model as run ${seen[$a$h]}"; continue; fi
      seen[$a$h]=$r
      if [[ -d "$CL/${a}_${M}_base/seed${r}_bench2drive220_gpu_still30" ]]; then continue; fi
      jobs+=("$p|$CL/${a}_${M}_base/seed${r}_batch${B}_gpu_still30")
    done
  done
  log "=== batch $B, $MODEL: ${#jobs[@]} models, $NS slots from port slot $S0 ==="

  local queue; queue=$(mktemp -d "$CL/.batch${B}_${M}_queue.XXXX")
  worker() {
    local slot=$1 i model out
    for i in "${!jobs[@]}"; do
      mkdir "$queue/$i" 2>/dev/null || continue  # claim job i (mkdir is atomic)
      model=${jobs[$i]%%|*}; out=${jobs[$i]#*|}
      mkdir -p "$out"; exec 9>"$out/.lock"       # held while this worker runs the job; other instances skip it
      flock -n 9 || { log "SKIP  slot $slot: $out (running in another instance)"; continue; }
      if [[ "$model" != orig && -f "$out/patch.sha256" && "$(cat "$out/patch.sha256")" != "$(sha256sum "$model" | cut -d' ' -f1)" ]]; then
        log "FAIL  slot $slot: $out holds a run of another model than $model"; continue
      fi
      if PYTHONPATH="$REPO/leaderboard" python3 -c "import json,sys; from leaderboard.utils.checkpoint_tools import not_driven; \
d=json.load(open(sys.argv[1]))['_checkpoint']; n,t=d['progress']; \
sys.exit(0 if n == t and len(d['records']) == t and not any(not_driven(r['status']) for r in d['records']) else 1)" "$out/g0/result.json" 2>/dev/null; then
        log "SKIP  slot $slot: $out (finished)"; continue
      fi
      log "START slot $slot: $out"
      if PORT_SLOT=$slot bash "$REPO/trel/closed_loop/launch.sh" "$model" "$out" "batch$B" "$MODEL" >>"$out/launcher.log" 2>&1 9>&-
      then log "DONE  slot $slot: $out"
      else log "FAIL  slot $slot: $out (see launcher.log; rerun to resume)"; fi
    done
  }
  local s pids=()
  for ((s = S0; s < S0 + NS; s++)); do worker "$s" & pids+=("$!"); sleep "${STAGGER_S:-60}"; done
  wait "${pids[@]}"
  rm -rf "$queue"
  log "=== batch $B finished ==="
}
# the whole script is read before it runs, so editing this file during a run cannot change the run
main; exit
