# E2ERep

This repository contains the artifact for our paper "On the Effectiveness of Open-Loop DNN Repair in End-to-End Autonomous Driving Systems", accepted at ISSRE 2026.

## News
  - [2026/12/05] **We now run UniAD without its test-time collision optimisation** (`use_col_optim=False`), in open loop and closed loop. This post-processing step moves the planned trajectory away from the occupancy predicted by UniAD, but its occupancy head was trained on the misaligned labels above. On the Bench2Drive val clips it adds collisions (660 vs 625 colliding frames out of 11,306) and slightly increases the L2 error. It also lies outside the network, so repairing the planning head cannot change it. The UniAD results in our paper used it.
  - [2026/12/04] We found that **UniAD's occupancy labels in Bench2DriveZoo are misaligned with its planning steps** (0.1 s vs 0.5 s apart) and reported it in an [issue](https://github.com/Thinklab-SJTU/Bench2Drive/issues/241). It is fixed in this repository. **The UniAD collision results in our paper were computed with the misaligned labels**; the VAD results are not affected.
  - [2026/12/04] We port the bug fixes of [Bench2DriveZoo v0.0.4](https://github.com/Thinklab-SJTU/Bench2DriveZoo/tree/uniad/vad-0.0.4) and keep the v0.0.3 checkpoints, data and routes. The open-loop results and the VAD closed-loop results **do not change**.
  - [2026/07/13] Our paper is accepted at ISSRE 2026.

## Abstract 

End-to-End (E2E) autonomous driving systems integrate perception, prediction, and planning into a unified DNN model. They have emerged as a key paradigm for the next-generation of autonomous driving. While the integrated architecture brings some benefits, these models can still make unsafe planning decisions, posing safety risks to the vehicle and other traffic participants. Once such faulty behaviors are observed, retraining the entire model is often costly and yields limited improvement. DNN repair has been proposed as a fine-grained alternative that uses a search algorithm to adjust some faulty model parameters to fix unsafe behaviors without full retraining. Inspired by these approaches, in this paper we present a practical experience report on the application of DNN repair for E2E models. In principle, during repair, the performance of each candidate repaired model should be assessed in a simulation environment (i.e., in a closed-loop manner) to check that the vehicle does not encounter any unsafe situation. However, such assessment is too costly due to the long simulation time and, so, it does not allow to repair the model in a scalable way. Therefore, in this paper, we investigate whether using open-loop metrics that check the quality of single inferences of the E2E model (which are much faster to compute) allows to effectively improve the model. To this aim, we propose a novel open-loop DNN repair approach for trajectory planning in E2E models. In the approach, we introduce a way to split repair data between correct and wrong data based on two open-loop metrics, i.e., L2 error and number of collisions. Moreover, we introduce three alternative fitness functions that make use of the two open-loop metrics in the assessment of the candidate repaired models. The approaches have been experimented on two representative E2E architectures, i.e., UNIAD and VAD. Key lessons from experiments include: our proposed approaches can improve the models under repair in terms of open-loop performance; however, these improvements are not always reflected in improvements on closed-loop performance.

![Overview](./assets/workflow.png)
<p align="center"><em>Fig. 1. Overview of E2ERep.</em></p>

## Overall Results

Fig. 2 and Fig. 3 report, for the two E2E models, the distributions across 10 runs of $\mu_{\text{L2-Err}}^{\text{test, fin}}$ and #${colls}^{test,fin}$ for the six versions of E2ERep, initialized with the three weight-selection percentages.

In the figure, the dashed red line identifies the performance of the original model $M_{\mathrm{orig}}$. We observe that, for each metric, most of the approaches are able to improve the metric in some of their repetitions, and some approaches consistently improve it in all repetitions. By comparing the results of UniAD (Fig. 2) and VAD (Fig. 3), we observe that, overall, the improvements are more consistent in VAD; for UniAD, some approaches are never able to improve #colls. Still, for UniAD there are approaches that consistently improve both $\mu_{\text{L2-Err}}^{\text{test, fin}}$ and #colls.


$\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad$ (a) $\mu_{\text{L2-Err}}^{\text{test, fin}}$

<img src="./assets/l2_3s_boxplot_uniad.png" width="840" alt="UniAD L2 error @ 3s" />

$\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad$ (b) &#35; $\mathrm{colls}^{\mathrm{test},\mathrm{fin}}$

<img src="./assets/collision_3s_boxplot_uniad.png" width="840" alt="UniAD collision @ 3s" />

<p align="center"><em>Fig. 2. UniAD — open-loop overall results.</em></p>

$\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad$ (a) $\mu_{\text{L2-Err}}^{\text{test, fin}}$

<img src="./assets/l2_3s_boxplot_vad.png" width="840" alt="VAD L2 error @ 3s" />

$\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad$ (b) &#35; $\mathrm{colls}^{\mathrm{test},\mathrm{fin}}$

<img src="./assets/collision_3s_boxplot_vad.png" width="840" alt="VAD collision @ 3s" />

<p align="center"><em>Fig. 3. VAD — open-loop overall results.</em></p>



## Two Target ADSs

We choose two most representative transformer-based E2E models, UniAD and VAD, as our targets. For both models, we directly use the pretrained checkpoints provided by [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive).

* [UniAD](https://github.com/OpenDriveLab/UniAD)
* [VAD](https://github.com/hustvl/VAD)

## Dataset

### For open-loop repair and evaluation

To produce repair and test data, we evenly partition the official [open-loop validation dataset](./Bench2DriveZoo/data/infos/b2d_infos_val.pkl) of [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), which contains 50 clips (i.e., sequences of multiple input
frames), into a repair dataset $D_{rep}$ and a test dataset $D_{test}$, with 25 clips each. After filtering out inputs with incomplete ground truth trajectories, for UniAD, we obtain 4,935 inputs for $D_{rep}$ and 6,371 inputs for $D_{test}$; for VAD, we obtain 4,685 inputs for $D_{rep}$ and 6,121 inputs for $D_{test}$.

### For closed-loop evaluation

We employ two closed-loop evaluation sets from [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), which consists of routes across interactive scenarios in the ADS simulator [CARLA](https://github.com/carla-simulator/carla). Specifically, `Bench2Drive220`, introduced in the [Bench2Drive paper](https://arxiv.org/abs/2406.03877), consists of 220 routes across 44 interactive scenarios. `Dev10`, introduced in the [DriveTransformer paper](https://arxiv.org/abs/2503.07656), contains 10 representative and challenging routes sampled from `Bench2Drive220`. The routes are stored under [`leaderboard/data/`](./leaderboard/data/).
 
## Experiment Environment

We conduct all the experiments on a system with the following specifications:

* Operating System: Ubuntu 22.04 LTS
* CPU: an Intel Core i9-14900K CPU
* GPU: an NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU
* Memory: 128GB

## Installation

E2ERep is built on top of [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) and [Bench2DriveZoo](https://github.com/Thinklab-SJTU/Bench2DriveZoo). It inherits their repository structure, their evaluation pipeline, and their UniAD and VAD implementations. The steps below cover the setup needed to run E2ERep. For anything concerning the underlying benchmark and models -- dataset download and preparation, CARLA setup, pretrained checkpoints, and the evaluation tools -- please refer to [`README_B2D.md`](./README_B2D.md) and [`Bench2DriveZoo/README.md`](./Bench2DriveZoo/README.md).

### Choosing a configuration

The required Python, CUDA, and compiler versions depend on your GPU. Pick the configuration that matches your hardware:

| | **Config A -- original Bench2Drive** | **Config B -- Blackwell / RTX 50 series** |
| --- | --- | --- |
| Target GPUs | compute capability up to 9.0 (Ampere, Ada, Hopper) | compute capability 10.0 and above (e.g. RTX PRO 6000 Blackwell, `sm_120`) |
| Python | 3.8 | 3.10 |
| PyTorch | cu118 build | cu128 build (tested with `torch 2.11.0+cu128`) |
| CUDA toolkit | 11.8 | 12.8 |
| Host compiler | GCC 9.4 | GCC 12 |
| CARLA egg | `carla-0.9.15-py3.7` | `carla-0.9.15-py3.10` |

Config B is mandatory on Blackwell GPUs, not merely recommended: the cu118 PyTorch wheels are compiled only up to `sm_90` and therefore cannot run on `sm_120` devices. You can check your GPU with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

All experiments reported in the paper were run on Config B.

In the steps below, lines marked **(A)** and **(B)** apply only to the corresponding configuration; unmarked lines apply to both.

### Steps

* **Step 1: Clone the repository:**
    ```bash
    ## This repository is currently anonymized for review.
    git clone <URL of the GitHub repository>
    ```
* **Step 2: Create environment:**
    ```bash
    conda create -n b2d_zoo python=3.8     # (A)
    conda create -n b2d_zoo python=3.10    # (B)
    conda activate b2d_zoo
    ```
* **Step 3: Install torch:**
    ```bash
    # (A)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    # (B)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    ```
* **Step 4: Set environment variables:**
    ```bash
    cd Bench2DriveZoo
    export CUDA_HOME=YOUR_CUDA_PATH/

    # (A) CUDA 11.8 with GCC 9.4
    export PATH=YOUR_GCC_PATH/bin:$PATH

    # (B) CUDA 12.8 requires a host compiler older than GCC 14.
    # If your conda environment ships GCC 14 (check with `$CXX --version`),
    # the mmcv build in Step 6 fails; point CC/CXX at GCC 12 explicitly:
    export CC=/usr/bin/gcc-12
    export CXX=/usr/bin/g++-12
    ```
* **Step 5: Install ninja and packaging:**
    ```bash
    pip install ninja packaging
    ```
* **Step 6: Install mmcv:**
    ```bash
    # (A)
    pip install -v -e .
    # (B) build isolation would pull an incompatible torch, so disable it
    pip install . --no-build-isolation --no-deps -v
    ```
    Verify the installation from a directory outside `Bench2DriveZoo`, so that the
    installed package is imported rather than the source tree:
    ```bash
    cd / && python -c "import mmcv; print(mmcv.__file__)"
    ```
* **Step 7: Prepare pretrained weights:**
    ```bash
    # create directory ckpts
    mkdir ckpts 
    ```
    Download the pretrained weights from [here](./Bench2DriveZoo/README.md) and put all `*.pth` in the `ckpts` directory.
* **Step 8: Link the team code:**
    ```bash
    ## Run from the repository root.
    mkdir -p leaderboard/team_code && cd leaderboard/team_code
    for f in ../../Bench2DriveZoo/team_code/*.py; do ln -sfn "$f" .; done
    cd ../..
    ```
* **Step 9: Prepare the dataset:**

    Place the Bench2Drive validation data under `Bench2DriveZoo/data/` as follows:
    ```text
    Bench2DriveZoo/data/
    |-- bench2drive/v1/<50 validation clips>/
    |-- infos/b2d_infos_val.pkl
    |-- infos/b2d_map_infos.pkl
    |-- others/b2d_motion_anchor_infos_mode6.pkl
    `-- splits/bench2drive_base_train_val_split.json
    ```
    Then split the map by town once; the datasets read the per-town arrays it writes to `infos/b2d_map_infos_by_town/`:
    ```bash
    cd Bench2DriveZoo/mmcv/datasets && python prepare_B2D.py --split_map && cd -
    ```
    See [`README_B2D.md`](./README_B2D.md) and [`Bench2DriveZoo/README.md`](./Bench2DriveZoo/README.md) for the download links and preparation scripts.
* **Step 10: Install CARLA for closed-loop evaluation:**
    ```bash
    ## Ignore the line about downloading and extracting CARLA if you have already done so.
    mkdir carla
    cd carla
    wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
    tar -xvf CARLA_0.9.15.tar.gz
    cd Import && wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/AdditionalMaps_0.9.15.tar.gz
    cd .. && bash ImportAssets.sh
    export CARLA_ROOT=YOUR_CARLA_PATH

    ## (B) The CARLA 0.9.15 release ships eggs only for Python 2.7 and 3.7.
    ## A Python 3.10 egg is provided in this repository; copy it into the CARLA tree.
    cp third_party/carla/carla-0.9.15-py3.10-linux-x86_64.egg "$CARLA_ROOT/PythonAPI/carla/dist/"

    ## Important!!! Otherwise, the python environment can not find carla package.
    ## Use the egg and the site-packages path matching your Python version.
    # (A)
    echo "$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.7-linux-x86_64.egg" >> YOUR_CONDA_PATH/envs/YOUR_CONDA_ENV_NAME/lib/python3.8/site-packages/carla.pth
    # (B)
    echo "$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.15-py3.10-linux-x86_64.egg" >> YOUR_CONDA_PATH/envs/YOUR_CONDA_ENV_NAME/lib/python3.10/site-packages/carla.pth
    ```
    Verify with `python -c "import carla; print('carla imported')"`.

    **Why an egg rather than a wheel?** The `.egg` and the `.whl` ship the same
    three files -- `carla/__init__.py`, `carla/command.py`, and the compiled
    `libcarla` extension -- and differ only in packaging metadata and in how they
    are used. A wheel is unpacked into `site-packages` by `pip install`, whereas an
    egg is used in place by putting its path on `sys.path` through `carla.pth`.
    [`leaderboard/scripts/run_evaluation.sh`](./leaderboard/scripts/run_evaluation.sh)
    locates the CARLA API by looking for `carla-0.9.15-py<major>.<minor>-linux-x86_64.egg`
    under `$CARLA_ROOT/PythonAPI/carla/dist`, so the egg is the supported option here.
    If you need a Python version for which no egg is available, official wheels are
    published on PyPI (`pip download carla==0.9.15 --no-deps`), and third-party builds
    for newer interpreters are available from
    [gezp/carla_ros](https://github.com/gezp/carla_ros/releases); in that case, set
    `CARLA_PY_EGG` or install the wheel and ignore the script's warning about the
    missing egg.

## Open-loop Repair

Open-loop repair, baseline JSON generation, and open-loop evaluation on the held-out PKL are orchestrated by [`scripts/run_experiment.py`](./scripts/run_experiment.py). Run from the repository root (not from `scripts/`).

Prerequisites: Bench2Drive-style data and info PKLs under `Bench2DriveZoo/data/` (Dataset above), checkpoints under `Bench2DriveZoo/ckpts/`, and the conda environment from Installation.

* **Paper split ($D_{rep}$ / $D_{test}$):** pass [`b2d_infos_val_partA_25clips.pkl`](./Bench2DriveZoo/data/infos/b2d_infos_val_partA_25clips.pkl) as `--repair-dataset` and [`b2d_infos_val_partB_25clips.pkl`](./Bench2DriveZoo/data/infos/b2d_infos_val_partB_25clips.pkl) as `--eval-dataset`.
* **Baselines and occupancy:** the open-loop baseline of the original model on a dataset is a JSON under `baseline/<model>/` (e.g. `baseline/VAD/b2d_val/vad_base_baseline_b2d_infos_val_partA_25clips.json`), generated once by `test.py --collect-data` if missing. Its occupancy grids, used for the collision check, are packed into one file next to it, `<baseline>.occ.npz`; test.py writes them frame by frame to `--occ-output-dir` (default: `occ_tmp` next to the baseline), and they are packed and the per-frame files removed afterwards. The grids hold the objects that the official planning metric sees, i.e. those left by the test pipeline's range and class filters.
* **Open-loop evaluation of the repaired model:** `--eval-mode cached` (default, VAD) runs only the repaired planning head on the decoder inputs cached in the baseline of `--eval-dataset` and computes the same metrics as `test.py` in seconds; `--eval-mode full` runs `test.py` on the images. `--skip-eval` repairs without evaluating on `--eval-dataset`.
* **Seeds:** `--repair-seed s` seeds run k with `s + k - 1` (random, NumPy and PyTorch), so that repeated runs can be reproduced; without it the runs are unseeded, as before.
* **Fitness evaluation:** at the start of a repair, the decoder inputs, expert trajectories and occupancy grids of all repair frames are loaded onto the GPU once ([`repair_common/frame_cache.py`](./repair_common/frame_cache.py); about 240 KB per frame, e.g. 1.1 GB for the 4,685 VAD partA frames). Each fitness evaluation then computes L2 errors and collisions for all frames with a few GPU operations (a few milliseconds instead of reading every occupancy file again), for both VAD and UniAD; the fitness values and frame counts are identical to the earlier per-frame CPU computation.
* **Closed-loop flag:** use `--closed-loop-eval False` for open-loop only; set `True` after CARLA is installed (Installation step 8).
* **Fitness:** `--fitness` is `CA`, `ER`, or `ERC`; use `all` to run all three in sequence. Abbreviations are case-insensitive.

* **Example (UniAD-base):** differential evolution; adjust GPU and repair hyperparameters as needed.

    ```bash
    cd <repository-root>
    python scripts/run_experiment.py \
      --model-type UniAD \
      --model-name UniAD_base \
      --rep-method Arachne_v2 \
      --search-algo DE \
      --fitness CA \
      --repair-dataset Bench2DriveZoo/data/infos/b2d_infos_val_partA_25clips.pkl \
      --eval-dataset Bench2DriveZoo/data/infos/b2d_infos_val_partB_25clips.pkl \
      --repair-alpha 0.5 \
      --repair-layers "planning_head.reg_branch.0" \
      --repair-num-weights 26 \
      --repair-particles-multiplier 2 \
      --repair-num-iterations 20 \
      --repair-early-stop-patience 5 \
      --time-horizon 3 \
      --eval-cuda-device 0 \
      --closed-loop-eval False
    ```

For VAD-base, use the same command with `--model-type VAD`, `--model-name VAD_base`, and `--repair-layers "pts_bbox_head.ego_fut_decoder.0 pts_bbox_head.ego_fut_decoder.2"`.

* **Repaired checkpoints are saved as patches.** A repair changes only a few weights, so instead of a full copy of the model (~0.7 GB for VAD, ~1 GB for UniAD) each run saves a lossless patch against the original checkpoint in `repair/repair_output/`:

    | Model | Patch (default) | Full checkpoint (only with `--save-full-ckpt True`) |
    |---|---|---|
    | VAD | `VAD_repaired_both_layers.patch.pt` | `VAD_repaired_both_layers.pth` |
    | UniAD | `UniAD_repaired_model.patch.pt` | `UniAD_repaired_model.pth` |

    A patch stores the changed positions and their final values in the original dtype, plus the path, size and SHA-256 of the original checkpoint; rebuilding writes the values back without arithmetic, so the result is bit-identical to the repaired model (each patch is checked right after it is saved). `repaired_model.pth` in the same folder holds only the weights of the repaired sub-module. [`scripts/run_experiment.py`](./scripts/run_experiment.py), [`scripts/batch_reeval_openloop.py`](./scripts/batch_reeval_openloop.py) and the closed-loop batch script rebuild a temporary full checkpoint on local disk for `test.py` or the CARLA agent and delete it afterwards (set `E2EREP_CKPT_TMP` to choose the directory); full `.pth` files of older runs are still accepted. Keep the original checkpoints in `Bench2DriveZoo/ckpts/` unchanged: a patch refuses to apply to a checkpoint with a different hash.

    ```bash
    # Rebuild a full checkpoint, e.g. for your own evaluation script
    python repair_common/ckpt_patch.py <run>/repair/repair_output/VAD_repaired_both_layers.patch.pt /tmp/vad_repaired.pth
    ```

    ```python
    # Or in Python, without writing a file
    from repair_common.ckpt_patch import load_patched
    ckpt = load_patched('<run>/repair/repair_output/VAD_repaired_both_layers.patch.pt')  # same dict as the full .pth
    ```

    Full checkpoints saved by older runs can be converted with [`mytools/ckpt/convert_full_ckpts.py`](./mytools/ckpt/convert_full_ckpts.py) (writes `<name>.patch.pt` next to each file and verifies it tensor by tensor); the same script with `--delete-verified` then removes the verified full files (dry run unless `--yes`).

* **CLI reference:**

    ```bash
    python scripts/run_experiment.py --help
    ```

* **Wrappers:** optional job scripts under `scripts/` may wrap cluster-specific paths; still run `python scripts/run_experiment.py` from the repository root unless the wrapper changes the working directory.

## Closed-loop Evaluation

* **Repository layout:** closed-loop scripts assume a Bench2Drive-style tree at the repository root. Version-controlled top-level directories include:

    ```
    <repository-root>/
    ├── assets/
    ├── assets_b2d/
    ├── baseline/
    ├── Bench2DriveZoo/
    ├── docs/
    ├── leaderboard/
    │   └── team_code/          ← agents here (or symlink; see below)
    ├── mytools/
    ├── repair_common/          ← Arachne core, PSO/DE optimizers, GPU frame cache for the fitness (frame_cache.py) and checkpoint patches (ckpt_patch.py), shared by UniAD and VAD
    ├── repair_uniad/
    ├── repair_vad/
    ├── scenario_runner/
    ├── scripts/
    └── tools/
    ```

* **Agents:** add Python agents under [`leaderboard/team_code/`](./leaderboard/team_code/) (for example `your_agent.py`). Pretrained weights stay under [`Bench2DriveZoo/ckpts/`](./Bench2DriveZoo/) as in Installation. Symlink Bench2DriveZoo agents instead of copying:

    ```bash
    cd leaderboard
    mkdir -p team_code
    ln -sf ../Bench2DriveZoo/team_code/* ./team_code/
    ```

* **Faster agents (GPU pre-processing):** [`vad_b2d_agent_gpu.py`](./Bench2DriveZoo/team_code/vad_b2d_agent_gpu.py) and [`uniad_b2d_agent_gpu.py`](./Bench2DriveZoo/team_code/uniad_b2d_agent_gpu.py) in `Bench2DriveZoo/team_code/` are faster versions of `vad_b2d_agent.py` and `uniad_b2d_agent.py` (whose driving stays unchanged), with the same camera resolution. They share [`gpu_preproc.py`](./Bench2DriveZoo/team_code/gpu_preproc.py): each camera image is processed as soon as CARLA sends it (the cameras arrive about 8 ms apart), and the image pre-processing runs on the GPU, with the per-tick constants (mean, 1/std, resize indices and weights) prepared once. The UniAD agent also speeds up the inference: the tracker checks its queries on the CPU instead of waiting for the GPU at every condition, and the map masks and (without the collision optimisation) the occupancy, which the planned trajectory does not depend on, are not computed.

    | Agent | Select with | Outputs vs. the original agent |
    |---|---|---|
    | `vad_b2d_agent_gpu.py` | `AGENT_IMPL=gpu` in the VAD closed-loop batch script (`--version normal` only) | the GPU resize is not bit-identical to cv2: planned waypoints differ by up to ~1.5 cm |
    | `uniad_b2d_agent_gpu.py` | `TEAM_AGENT=Bench2DriveZoo/team_code/uniad_b2d_agent_gpu.py` at the top of the UniAD evaluation scripts | identical (the UniAD pipeline has no resize; the planned trajectories are bit-identical) |

    ```bash
    AGENT_IMPL=gpu bash leaderboard/scripts/batch_closed_loop_eval_vad_based_on_best_open_loop_setting.sh ...
    ```

    For VAD on a Town12 route of Bench2Drive220 (one instance, RTX PRO 6000) one tick takes about 210 ms instead of 442 ms; the rest is mostly VAD inference (~100 ms) and the rendering of the six cameras (~50 ms). For UniAD next to four running CARLA instances on the same GPU, one inference takes 0.52 s instead of 2.83 s; the gain is smaller when the GPU is less busy.

* **Saved images:** with `SAVE_PATH` set, the VAD and UniAD agents save the camera images and the BEV every 10 ticks as JPEG (quality 85; about 5x smaller than PNG). `SAVE_IMAGES` chooses the views: `all` (default: six cameras and BEV), `front` (front camera only) or `0` (no images); the per-frame `meta/` JSON is always saved. Images do not affect driving.

* **Run evaluations:**

    Multi-GPU: set `TASK_NUM`, `GPU_RANK_LIST`, `TASK_LIST`, `TEAM_AGENT`, and `TEAM_CONFIG`. Single GPU: run `run_evaluation_single_*.sh` and edit `BASE_ROUTES`, `TEAM_*`, and related variables at the top (for `Dev10`, point `BASE_ROUTES` at `leaderboard/data/drivetransformer_bench2drive_dev10` instead of `Bench2Drive220`; see comments in those scripts). Debug images can use a lot of disk space.

    * **Baseline UniAD:**
        ```bash
        # Multi-GPU
        bash leaderboard/scripts/run_evaluation_multi_uniad.sh

        # Single-GPU (edit script header for routes and checkpoints)
        bash leaderboard/scripts/run_evaluation_single_uniad.sh
        ```
    * **Baseline VAD:**
        ```bash
        bash leaderboard/scripts/run_evaluation_multi_vad.sh

        bash leaderboard/scripts/run_evaluation_single_vad.sh
        ```
    * **Repaired UniAD:**
        ```bash
        bash leaderboard/scripts/batch_closed_loop_eval_uniad_based_on_best_open_loop_setting.sh <EXPERIMENT_OR_PARENT_DIR>
        ```
    * **Repaired VAD:**
        ```bash
        bash leaderboard/scripts/batch_closed_loop_eval_vad_based_on_best_open_loop_setting.sh <EXPERIMENT_OR_PARENT_DIR>
        ```
        For both scripts above, see the comments at the top of each file for the repaired-checkpoint layout, `--routes`, `--version`, and related flags (inputs come from [`scripts/run_experiment.py`](./scripts/run_experiment.py)). The VAD script accepts the patch (`VAD_repaired_both_layers.patch.pt`) or a full `.pth` of an older run; a patch is rebuilt into a temporary full checkpoint for each route set and deleted afterwards.

* **Visualization:** sequential frames with canbus text for debugging.

    ```
    python tools/generate_video.py -f your_rgb_folder/
    ```

* **Metric:**

    Make sure there are exactly **220** routes in your merged JSON for  `Bench2Drive220`. **Failed** / **Crashed** status is also acceptable. Otherwise, the headline metrics are inaccurate.

    * [`tools/merge_route_json.py`](./tools/merge_route_json.py) builds `merged.json` from per-route JSON fragments.
    * [`tools/ability_benchmark.py`](./tools/ability_benchmark.py) reads routes from the `-f` XML (`total_routes = len(routes)`).
    * [`tools/efficiency_smoothness_benchmark.py`](./tools/efficiency_smoothness_benchmark.py) needs `metric_info` logged during evaluation (see Bench2Drive team-agent notes).

    ```bash
    # Merge eval json and get driving score and success rate
    # This script will assume the total number of routes with results is 220. If there is not enough, the missed ones will be treated as 0 score.
    python tools/merge_route_json.py -f your_json_folder/

    # Get multi-ability results (use the XML that matches the evaluated route set)
    python tools/ability_benchmark.py -f leaderboard/data/bench2drive220.xml -r your_json_folder/merged.json
    python tools/ability_benchmark.py -f leaderboard/data/drivetransformer_bench2drive_dev10.xml -r your_json_folder/merged.json

    # Get driving efficiency and driving smoothness results
    python tools/efficiency_smoothness_benchmark.py -f your_json_folder/merged.json -m your_metric_folder/
    ```

## Deal with CARLA

This part comes from Bench2Drive, but it's important to deal with some bugs caused by Carla. Thanks to the author of Bench2Drive.

- CARLA has complex dependencies and is not stable. Please check the issue section of CARLA **very carefully**.
- Use tools/clean_carla.sh frequently and multiple times. Some CARLA processes are difficult to kill. Be sure to clean_carla could avoid lots of bugs.
- In our evaluation tools, the launch of CARLA is automatic: https://github.com/Thinklab-SJTU/Bench2Drive/tree/main/leaderboard/leaderboard/leaderboard_evaluator.py#L203. But you could always start CARLA by the one single command line to debug.
- CARLA is not controlled CUDA_VISIBLE_DEVICES! It is controlled by -graphicsadapter in the command line. **Interestingly, in some machines, for some unknown reasons, -graphicsadapter=1 is not available.** For example, with 4 GPUS, it might be: GPU0 -graphicsadapter=0, GPU1  -graphicsadapter=2, GPU2 -graphicsadapter=3, GPU3  -graphicsadapter=4.
- The conflict of PORT is frequently happened. Use lsof-i:YOUR_PORT frequently to avoid conflict. Avoid use small port numbers (<10000 could be unsafe).
- *4.26.2-0+++UE4+Release-4.26 522 0 Disabling core dumps*. Only showing these two lines without termination is good. *WARNING: lavapipe is not a conformant vulkan implementation, testing use only.* is bad.
- **If you face issues, always try to start CARLA in one single line to make sure CARLA could run.** If CARLA is finished immediately, it is very possible to be related to Vulkan. *Try /usr/bin/vulkaninfo | head -n 5*
- Re-install vulkan might be helpful *sudo apt install vulkan-tools; sudo apt install vulkan-utils*  In the end, you need to make sure your vulkan is correct. We have tested *Vulkan Instance Version: 1.x WARNING: lavapipe is not a conformant vulkan implementation, testing use only.* and version 1.1/1.2/1.3 works fine.
- We find that nvidia driver version 470 is good all the time. 515 has some problems but okay. 550 has lots of bugs.
- *sleep* is important to avoid crash of CARLA. For example, https://github.com/Thinklab-SJTU/Bench2Drive/blob/main/leaderboard/leaderboard/leaderboard_evaluator.py#L207, the sleep time should be extended for slower machines. When it comes to multi-gpu evaluation, https://github.com/Thinklab-SJTU/Bench2Drive/blob/main/leaderboard/scripts/run_evaluation_multi_uniad.sh#L58, the sleep time should also be extended for slower machines.

## Acknowledgements

This project builds on prior open-source efforts; we are grateful to their authors and maintainers. In particular, we acknowledge:

* [scenario_runner](https://github.com/carla-simulator/scenario_runner)
* [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
* [leaderboard](https://github.com/carla-simulator/leaderboard)
* [UniAD](https://github.com/OpenDriveLab/UniAD)
* [VAD](https://github.com/hustvl/VAD)

Our thanks also go to everyone behind the many other libraries and tools used throughout the codebase.
