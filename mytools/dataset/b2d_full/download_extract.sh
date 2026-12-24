#!/bin/bash
# Download the selected Bench2Drive-Full clips one at a time, keep only what
# the camera-only models and prepare_B2D.py need, and delete the archive.
#
# Kept per clip: anno/, expert_assessment/, camera/rgb_{6 cams}/,
#                camera/depth_{6 cams}/ (only for the occlusion filter in
#                prepare_B2D.py; delete with --drop_depth after the infos exist).
# Dropped: lidar/, radar/, camera/{semantic,instance}_*, camera/rgb_top_down.
#
# Usage:
#   download_extract.sh [repair|repair-rank2|repair-rank3|selection|all] \
#       [DEST] [STAGE] [RATE=40M]
# Resumable: a clip with DEST/<clip>/.complete is skipped.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPLIT="${1:-all}"
DEST="${2:-$HERE/../../../Bench2DriveZoo/data/bench2drive/full_v1}"  # gitignored; prepare_B2D lists only v1/
STAGE="${3:-${TMPDIR:-/tmp}/b2d_full_stage_$USER}"   # local disk, not the NAS
RATE="${4:-40M}"
URL="https://huggingface.co/datasets/rethinklab/Bench2Drive-Full/resolve/main"
CAMS="front front_left front_right back back_left back_right"

RANK_FILTER=""
case "$SPLIT" in
  repair) CSVS=("$HERE/full_repair_clips.csv") ;;
  repair-rank2) CSVS=("$HERE/full_repair_clips.csv"); RANK_FILTER=2 ;;
  repair-rank3) CSVS=("$HERE/full_repair_clips.csv"); RANK_FILTER=3 ;;
  selection) CSVS=("$HERE/full_selection_clips.csv") ;;
  all) CSVS=("$HERE/full_repair_clips.csv" "$HERE/full_selection_clips.csv") ;;
  *) echo "usage: $0 [repair|repair-rank2|repair-rank3|selection|all] [DEST] [STAGE] [RATE]" >&2; exit 2 ;;
esac

mkdir -p "$DEST" "$STAGE"
LOG="$HERE/download_${SPLIT}.log"
echo "$(date '+%F %T') start split=$SPLIT dest=$DEST stage=$STAGE rate=$RATE" | tee -a "$LOG"

members() {  # tar member names to keep; $1 = clip dir as stored ("clip" or "./clip")
  echo "$1/anno" "$1/expert_assessment"
  for c in $CAMS; do echo "$1/camera/rgb_$c" "$1/camera/depth_$c"; done
}

n_ok=0; n_fail=0
download_csv() {
  local csv="$1"
  while IFS=, read -r rank scen clip town size; do
    size="${size%$'\r'}"   # csv module writes \r\n
    [[ "$rank" == "rank" ]] && continue
    [[ -n "$RANK_FILTER" && "$rank" != "$RANK_FILTER" ]] && continue
    if [[ -f "$DEST/$clip/.complete" ]]; then n_ok=$((n_ok+1)); continue; fi

    tgz="$STAGE/$clip.tar.gz"
    ok=0
    for try in 1 2 3; do
      # abort a stalled transfer (<100 kB/s for 60 s); -C - resumes on retry
      curl -sS -L --fail -C - --limit-rate "$RATE" --speed-limit 100000 --speed-time 60 \
           -o "$tgz" "$URL/$clip.tar.gz"
      got=$(stat -c %s "$tgz" 2>/dev/null || echo 0)
      if [[ "$got" == "$size" ]]; then ok=1; break; fi
      echo "$(date '+%T') $clip: size $got != $size (try $try)" | tee -a "$LOG"
      [[ "$got" -gt "$size" ]] && rm -f "$tgz"
      sleep 10
    done
    if (( ! ok )); then n_fail=$((n_fail+1)); echo "FAIL download $clip" | tee -a "$LOG"; continue; fi

    rm -rf "$DEST/$clip"
    # Some archives store "./clip/...", others "clip/...". A few TJunction
    # archives use T_Junction as their internal root although the published
    # filename and manifest use TJunction, so derive the root from the archive
    # and rename it to the manifest clip name after extraction.
    first=$(tar -tzf "$tgz" 2>/dev/null | head -n 1)
    root="${first#./}"
    root="${root%%/*}"
    [[ "$first" == ./* ]] && root="./$root"
    # shellcheck disable=SC2046
    if tar -xzf "$tgz" -C "$DEST" $(members "$root"); then
      extracted_root="${root#./}"
      if [[ "$extracted_root" != "$clip" ]]; then
        rm -rf "$DEST/$clip"
        mv "$DEST/$extracted_root" "$DEST/$clip"
      fi
      touch "$DEST/$clip/.complete"
      rm -f "$tgz"
      n_ok=$((n_ok+1))
      echo "$(date '+%T') ok [$scen] $clip $(du -sh "$DEST/$clip" | cut -f1)" | tee -a "$LOG"
    else
      n_fail=$((n_fail+1)); echo "FAIL extract $clip (archive kept: $tgz)" | tee -a "$LOG"
    fi
  done < "$csv"
}

for csv in "${CSVS[@]}"; do
  download_csv "$csv"
done

echo "$(date '+%F %T') done: $n_ok ok, $n_fail failed" | tee -a "$LOG"
