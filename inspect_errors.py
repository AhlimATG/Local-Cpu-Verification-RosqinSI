import csv
from pathlib import Path

windows_path = Path("results/windows.csv")
thr = 0.3

if not windows_path.exists():
    print("Could not find results/windows.csv.")
    raise SystemExit(1)

with open(windows_path, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print(f"Total rows in windows.csv: {len(rows)}")

false_positives = []
false_negatives = []

for r in rows:
    clip = r.get("clip", "")
    t_start = float(r.get("t_start", 0.0))
    sim = float(r.get("sim", 0.0))
    user_frac = float(r.get("user_frac", 0.0))
    other_frac = float(r.get("other_frac", 0.0))

    # A window has ground-truth "user" speech when user_frac > 0
    is_user = user_frac > 0.0
    pred_user = sim >= thr

    if pred_user and not is_user:
        false_positives.append((sim, clip, t_start, user_frac, other_frac))
    elif (not pred_user) and is_user:
        false_negatives.append((sim, clip, t_start, user_frac, other_frac))

print(f"\nAt threshold {thr} (ground truth: user_frac > 0.0):")
print(f"False Positives (said YOU when user_frac == 0): {len(false_positives)}")
for sim, clip, t_start, u_frac, o_frac in sorted(false_positives, key=lambda x: -x[0])[:15]:
    print(f"  FP | {clip} | t_start={t_start}s | sim={sim:.4f} | user_frac={u_frac:.2f} | other_frac={o_frac:.2f}")

print(f"\nFalse Negatives (missed YOU when user_frac > 0): {len(false_negatives)}")
for sim, clip, t_start, u_frac, o_frac in sorted(false_negatives, key=lambda x: x[0])[:15]:
    print(f"  FN | {clip} | t_start={t_start}s | sim={sim:.4f} | user_frac={u_frac:.2f} | other_frac={o_frac:.2f}")