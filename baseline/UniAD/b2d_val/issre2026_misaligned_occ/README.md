# ISSRE 2026 UniAD baselines (misaligned occupancy)

These are the UniAD open-loop baselines used in our ISSRE 2026 paper. Their occupancy labels have a bug: step k shows the scene 0.1·k s ahead instead of 0.5·k s ([Bench2Drive#241](https://github.com/Thinklab-SJTU/Bench2Drive/issues/241)). So the UniAD collision numbers in these files, and in the paper, are too high.

We keep them unchanged so that the paper's numbers can be reproduced. The corrected baseline for UniAD-base is in `../uniad_base_baseline_b2d_infos_val_partA_25clips*`. The paper only uses UniAD-base; the UniAD-tiny files were generated alongside it and are not regenerated.
