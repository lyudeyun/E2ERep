# Repair and fine-tuning of the planning head

This folder holds the code of the journal extension of E2ERep. It compares several ways of updating the planning head of VAD-base and UniAD-base, in open loop and in closed loop. The conference version is described in the [top-level README](../README.md).

> **Work in progress.** The experiments are still running, so commands and settings may change.

## Approaches

The *target layers* are the hidden layers of the planning head that E2ERep repairs: `ego_fut_decoder.0` and `ego_fut_decoder.2` for VAD, `reg_branch.0` for UniAD.

| Approach | What it updates | Optimiser | Script |
|---|---|---|---|
| E2ERep | weights chosen by fault localisation | differential evolution (DE) | `scripts/run_experiment.py` |
| RandomRep | the random weights of RGR | DE | `scripts/run_experiment.py --repair-localized-weights` |
| LGR | the weights localised by E2ERep | gradient descent | `run_gradient_repair.py --technique lgr` |
| RGR | as many weights per layer as LGR, drawn at random | gradient descent | `run_gradient_repair.py --technique rgr` |
| LoRA-R | a low-rank update of the target layers | gradient descent | `run_gradient_repair.py --technique lora` |
| DenseGR | all weights and biases of the target layers | gradient descent | `run_gradient_repair.py --technique dense` |
| RandPert | random noise on the weights localised by E2ERep, with the same norm per layer as E2ERep's change | none (control) | `run_gradient_repair.py --technique randpert` |

All approaches except RandPert can be run with two objectives:

| Objective | DE (`--fitness`) | Gradient descent (`--objective`) |
|---|---|---|
| L2 error and collisions | `ERC` | `erc` |
| Training loss of the model | `VAD` or `UNIAD` | `vad` or `uniad` |

## Files

```
trel/
├── repair/
│   ├── run_gradient_repair.py     runs LGR, RGR, LoRA-R, DenseGR and RandPert, and chooses their hyper-parameters
│   ├── techniques.py              which parameters each approach updates
│   ├── training.py                training loop
│   ├── losses.py                  objectives and open-loop metrics
│   ├── cache.py                   loads the frames; writes the plan context of UniAD
│   ├── select_e2erep_config.py    chooses the configuration of E2ERep
│   └── test_losses.py             checks of the collision loss (needs no data)
├── closed_loop/
│   ├── run_batch.sh               drives all repaired models on one batch of 44 routes
│   ├── launch.sh                  drives one model
│   └── run_group.sh               drives one group of routes (called by launch.sh)
├── analysis/
│   ├── openloop_table.py          open-loop results and tests
│   ├── closedloop_table.py        closed-loop results and tests
│   ├── closedloop_outcomes.py     closed-loop figures
│   └── stats.py                   statistical tests
└── results/                       outputs (not in git)
```

DE, the fitness functions and the checkpoint patches are in [`repair_common/`](../repair_common), [`repair_vad/`](../repair_vad) and [`repair_uniad/`](../repair_uniad). The scripts that build the repair and selection datasets are in [`mytools/dataset/b2d_full/`](../mytools/dataset/b2d_full).

## Setup

Install the environment, the checkpoints and CARLA as described in the [top-level README](../README.md#installation). LoRA-R also needs `loralib`:

```bash
pip install loralib==0.1.2
```

Run all commands from the root of the repository, with

```bash
export PYTHONPATH=$PWD:$PWD/Bench2DriveZoo
python trel/repair/test_losses.py      # quick check
```

The closed-loop scripts contain paths of our machine. Before using them, adapt the conda path in `launch.sh`, `REPO` in `run_batch.sh`, and both in `run_group.sh`. The conda environment is called `b2d_zoo`.

## 1. Data

| Dataset | Content | Used for |
|---|---|---|
| Repair | 132 clips of Bench2Drive-Full, three per scenario type | repair and training |
| Selection | 44 other clips of Bench2Drive-Full, one per scenario type | hyper-parameters, and the training step that gradient descent returns |
| Test (open loop) | the 50 validation clips of Bench2Drive-Base (`b2d_infos_val.pkl`) | open-loop results only |
| Test (closed loop) | 44 of the 220 routes of Bench2Drive, one per scenario type | closed-loop results only |

The clips are listed in `full_repair_clips.csv` and `full_selection_clips.csv`. They overlap neither with Bench2Drive-Base nor with the 220 evaluation routes. The routes are batch 1 of `leaderboard/data/bench2drive220_batches.json`.

**Download the clips and build the info files.** The archives have 58 GB in total and are deleted one by one after extraction.

```bash
bash mytools/dataset/b2d_full/download_extract.sh all
python mytools/dataset/b2d_full/make_infos.py --split repair
python mytools/dataset/b2d_full/make_infos.py --split selection
```

**Collect the outputs of the original models.** Repair and evaluation work on cached inputs of the planning head. They are collected once for the repair and the selection dataset. The commands below are for the repair dataset. For the selection dataset, use `S=full_selection_44clips`.

```bash
R=$PWD; S=full_repair_132clips

# VAD
B=$R/baseline/VAD/b2d_full/vad_base_baseline_b2d_infos_$S
(cd Bench2DriveZoo && python adzoo/vad/test.py \
    adzoo/vad/configs/VAD/VAD_base_e2e_b2d.py ckpts/vad_b2d_base.pth \
    --launcher none --eval bbox --tmpdir tmp --eval-options jsonfile_prefix=None \
    --cfg-options data.test.ann_file=$R/Bench2DriveZoo/data/infos/b2d_infos_$S.pkl \
    --collect-data --data-output $B.json --occ-output-dir ${B}_occ_tmp --plan-ctx-output $B.planctx.npz)
python -c "from repair_common.frame_cache import pack_occ; pack_occ('$B.json', 'occ', delete=True)"

# UniAD
B=$R/baseline/UniAD/b2d_full/uniad_base_baseline_b2d_infos_$S
(cd Bench2DriveZoo && torchrun --nproc_per_node=1 adzoo/uniad/test.py \
    adzoo/uniad/configs/stage2_e2e/base_e2e_b2d.py ckpts/uniad_base_b2d.pth \
    --launcher pytorch --out '' \
    --cfg-options data.test.ann_file=$R/Bench2DriveZoo/data/infos/b2d_infos_$S.pkl \
        model.planning_head.use_col_optim=False data.workers_per_gpu=4 \
    --collect-data --data-output $B.json --occ-output-dir ${B}_occ_tmp)
python -c "from repair_common.frame_cache import pack_occ; pack_occ('$B.json', 'seg', delete=True)"
python baseline/convert_uniad_to_vad_metrics.py $B.json ${B}_vadRule.json
cp $B.occ.npz ${B}_vadRule.occ.npz
python trel/repair/cache.py ${B}_vadRule.json Bench2DriveZoo/data/infos/b2d_infos_$S.pkl
```

The `.planctx.npz` files are needed only for the training losses.

The test dataset needs the same files in `baseline/VAD/b2d_val/` and `baseline/UniAD/b2d_val/`, with `S=val` and without the plan context.

## 2. Open-loop repair

The examples are for VAD. The folder names matter, because the closed-loop and analysis scripts look for them:

| Approach | Folder in `trel/results/openloop/` for VAD | For UniAD |
|---|---|---|
| E2ERep, RandomRep | `<approach>_vad_base` | `<approach>_uniad_base` |
| LGR, RGR, LoRA-R, DenseGR, RandPert | `<approach>_vad_base` | `uniad/<approach>_uniad_base` |

`<approach>` is `e2erep`, `randomrep`, `lgr`, `rgr`, `lora`, `densegr` or `randpert`. Runs with the training loss add `_vadloss` or `_uniadloss`, as in `lgr_vadloss_vad_base`.

**Choose the configuration of E2ERep** on the selection dataset (18 configurations with ten runs each):

```bash
python trel/repair/select_e2erep_config.py --model VAD --runs 10 --jobs 3 --paper ''
```

**E2ERep.** `Arachne_v2` is the fault localisation FL_adv.

```bash
python scripts/run_experiment.py --model-type VAD --model-name VAD_base \
    --rep-method Arachne_v2 --search-algo DE --fitness ERC \
    --repair-num-weights 105 --repair-particles-multiplier 2 \
    --repair-num-iterations 50 --repair-early-stop-patience 5 --repair-alpha 0.5 --time-horizon 3 \
    --repair-dataset Bench2DriveZoo/data/infos/b2d_infos_full_repair_132clips.pkl \
    --baseline-json baseline/VAD/b2d_full/vad_base_baseline_b2d_infos_full_repair_132clips.json \
    --eval-dataset Bench2DriveZoo/data/infos/b2d_infos_val.pkl \
    --num-runs 5 --repair-seed 1 --exp-dir trel/results/openloop/e2erep_vad_base
```

For UniAD, change the model, the folders and `--repair-num-weights` (26). Pass the original baseline JSON, not the `_vadRule.json`. The script finds the `_vadRule.json` next to it.

**LGR, RGR, LoRA-R and DenseGR.** First choose the learning rate, the batch size and, for LoRA-R, the rank on the selection dataset. LGR and RGR use the weights of the ten selection runs of E2ERep for this.

```bash
W=trel/results/openloop/e2erep_config_selection/FLadv_ERC_High
python trel/repair/run_gradient_repair.py --model VAD --technique lgr --objective erc --epochs 3 \
    --lr 2e-6 2e-5 2e-4 2e-3 2e-2 --batch-size 8 32 --lr-runs 10 --num-runs 0 \
    --localized $W/*/repair/repair_output/localized_weights.json \
    --out trel/results/openloop/lr_selection_vad
```

The choice is stored in `<out>/LGR_lr_selection.json`. Then run the approach five times with the chosen values. Run *k* uses the weights of E2ERep's run *k*:

```bash
python trel/repair/run_gradient_repair.py --model VAD --technique lgr --objective erc --epochs 3 \
    --lr <chosen_lr> --batch-size <chosen_batch_size> --num-runs 5 \
    --localized trel/results/openloop/e2erep_vad_base/*_[1-5]/repair/repair_output/localized_weights.json \
    --out trel/results/openloop/lgr_vad_base
```

RGR takes the same options. LoRA-R and DenseGR do not take `--localized`. LoRA-R needs `--rank`, with the candidates `4 16` for the choice.

**RandomRep** needs the runs of RGR. Use the command of E2ERep with another `--exp-dir` and

```bash
    --repair-localized-weights trel/results/openloop/rgr_vad_base/*/repair/repair_output/localized_weights.json
```

**RandPert** needs the runs of E2ERep:

```bash
python trel/repair/run_gradient_repair.py --model VAD --technique randpert --num-runs 5 --device cpu \
    --source trel/results/openloop/e2erep_vad_base/VAD_base_* --out trel/results/openloop/randpert_vad_base
```

Each run folder holds the log, a patch against the original checkpoint (`repair/repair_output/*.patch.pt`) and the results on the test dataset (`open_loop_eval/`). Existing gradient-based runs are never overwritten.

## 3. Closed-loop evaluation

```bash
# original model and all approaches, runs 1 to 5, on batch 1; two CARLA instances on port slots 4 and 5
bash trel/closed_loop/run_batch.sh 1 2 4

# the same for UniAD
MODEL=UniAD bash trel/closed_loop/run_batch.sh 1 2 4

# the original model and only some approaches
APPROACHES="lgr_vadloss densegr_vadloss" bash trel/closed_loop/run_batch.sh 1 2 4

# one model
bash trel/closed_loop/launch.sh <patch.pt | orig> <out_dir> batch1 VAD
```

* **Only some runs:** set `RUNS`, for example `RUNS="4 5"`. The default is runs 1 to 5.
* **Several runs of the original model:** set `ORIG_RUNS="1 2 3"`. CARLA is not deterministic, so its runs differ.
* **Resuming:** run the same command again. Finished models are skipped, and unfinished ones continue. An output folder belongs to one patch, and the scripts refuse to continue it with another one.
* **Ports:** slot *s* uses CARLA port 2400+200*s* and traffic-manager port 8400+200*s*, always on GPU 0.
* **Standing still:** a route ends once the car has stood still for 30 s of game time (below 0.1 m/s) without a traffic reason. A red or yellow light is a traffic reason, and so is moving traffic within 60 m while the car is in a junction or at most 20 m before one. Set `EARLY_STOP_STILL_S=0` to switch this rule off.
* **Simulator crashes:** the evaluation restarts and repeats the route. Some routes crash CARLA at the same point every time. If two crashes of a route are at most 5 s of game time apart, the route gets a time limit 5 s before the earlier one.

## 4. Tables and figures

Run these scripts in this order, and add `--model UniAD` for UniAD:

```bash
python trel/analysis/openloop_table.py                # open-loop scores and tests
python trel/analysis/closedloop_table.py              # closed-loop scores and tests
python trel/analysis/openloop_table.py --tests-only   # adds the closed-loop columns to the results table
python trel/analysis/closedloop_outcomes.py           # closed-loop figures
```

The summaries are written to `trel/results/` as JSON. The LaTeX rows and the figures go to `trel/results/tables/` and `trel/results/figures/`. Only runs with a valid result on all 44 routes are counted.

## Settings not listed in the paper

| Setting | Value |
|---|---|
| DE crossover rate (CR) | 0.9 |
| DE mutation factor (F) | 0.8 |
| DE search bounds | range of the original weights of the layer, extended by half of this range on each side |
| LoRA scaling | `alpha = r`, so the update is not rescaled |
| Learning-rate warm-up | linear over the first 500 steps, from one third of the learning rate |
| Evaluation on the selection dataset | 20 times per epoch; the best model is returned, which can be the original one |
| Weight decay of LGR and RGR | on the selected weights only |
| Seeds | DE: run *k* uses seed *k* (`--repair-seed 1`). Gradient descent and RandPert: seed *k* - 1 |
