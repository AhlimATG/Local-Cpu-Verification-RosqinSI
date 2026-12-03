import stage1_isolation as s1

s1.WIN = int(1.0 * s1.SR)
s1.HOP = int(0.5 * s1.SR)

import sys
sys.argv = [
    "stage1_isolation.py",
    "--enroll", "enroll.wav",
    "--clips", "synth_clips",
    "--labels", "synth_labels.csv",
    "--out", "results_ablation_win_1.0s",
]
s1.main()
