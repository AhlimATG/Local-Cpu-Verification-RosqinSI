import argparse
import csv
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

SR = 16000
WIN = int(1.5 * SR)   # 1.5 s window length (24,000 samples)
HOP = int(0.5 * SR)   # 0.5 s hop step (8,000 samples)
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]


def load_model():
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": "cpu"},
        local_strategy=LocalStrategy.COPY,
    )


def embed(model, wav: np.ndarray) -> torch.Tensor:
    """wav: 1D float32 mono numpy array. Returns a unit-norm embedding tensor."""
    with torch.no_grad():
        x = torch.from_numpy(wav).unsqueeze(0)
        e = model.encode_batch(x).squeeze()
        return torch.nn.functional.normalize(e, dim=0)


def enroll(model, path: Path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, f"{path} must be {SR} Hz (got {sr})"
    if wav.ndim > 1:
        wav = wav.mean(axis=1).astype(np.float32)
    v_user = embed(model, wav)
    wav[:] = 0.0  # discard enrollment waveform array in place
    return v_user


def stream_clip(model, v_user: torch.Tensor, path: Path, proc: psutil.Process) -> list[dict]:
    """Streams audio in 0.5 s hops inside a 1.5 s ring buffer, then zeroes the buffer."""
    rows = []
    ring = np.zeros(WIN, dtype=np.float32)
    filled = 0

    with sf.SoundFile(str(path)) as f:
        assert f.samplerate == SR, f"{path} must be {SR} Hz (got {f.samplerate})"
        while True:
            chunk = f.read(HOP, dtype="float32")
            if len(chunk) < HOP:
                break
            if chunk.ndim > 1:
                chunk = chunk.mean(axis=1).astype(np.float32)

            ring[:-HOP] = ring[HOP:]
            ring[-HOP:] = chunk
            chunk[:] = 0.0
            filled += HOP

            if filled < WIN:
                continue

            t0 = time.perf_counter()
            e = embed(model, ring)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            sim = float(torch.dot(v_user, e))

            t_start = round((filled - WIN) / SR, 2)
            rows.append({
                "clip": Path(path).name,
                "t_start": t_start,
                "sim": round(sim, 4),
                "latency_ms": round(latency_ms, 1),
                "rss_mb": round(proc.memory_info().rss / 1e6, 1),
            })

    ring[:] = 0.0
    assert not ring.any(), "raw audio buffer was not cleared"
    return rows


def load_labels(path: Path):
    segs, cond = {}, {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            clip_name = r["clip"].strip()
            segs.setdefault(clip_name, []).append(
                (float(r["start"]), float(r["end"]), r["speaker"].strip())
            )
            cond[clip_name] = r["condition"].strip()
    return segs, cond


def coverage(segs, speaker: str, t0: float, t1: float) -> float:
    pts = np.linspace(t0, t1, 60, endpoint=False)
    mine = [(s, e) for s, e, sp in segs if sp == speaker]
    if not mine:
        return 0.0
    return float(np.mean([any(s <= p < e for s, e in mine) for p in pts]))


def prf(rows: list[dict], thr: float):
    tp = fp = fn = 0
    for r in rows:
        pred = r["sim"] >= thr
        truth = r.get("user_frac", 0.0) >= 0.5
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif (not pred) and truth:
            fn += 1
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * rc / (p + rc)) if (p + rc) else 0.0
    return p, rc, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enroll", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    proc = psutil.Process()

    model = load_model()
    v_user = enroll(model, Path(args.enroll))
    segs, cond = load_labels(Path(args.labels)) if args.labels else ({}, {})

    clips = sorted(Path(args.clips).glob("*.wav"))
    assert clips, f"no .wav files found in {args.clips}"

    all_rows = []
    for clip in clips:
        rows = stream_clip(model, v_user, clip, proc)
        for r in rows:
            if segs:
                s = segs.get(clip.name, [])
                t0, t1 = r["t_start"], r["t_start"] + (WIN / SR)
                r["user_frac"] = round(coverage(s, "user", t0, t1), 2)
                r["other_frac"] = round(coverage(s, "other", t0, t1), 2)
                r["condition"] = cond.get(clip.name, "unlabeled")
        all_rows.extend(rows)
        print(f"{clip.name}: {len(rows)} windows")

    windows_path = out_dir / "windows.csv"
    with open(windows_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    lat = [r["latency_ms"] for r in all_rows]
    print(f"\nLatency per window (CPU): median {np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms")
    print(f"Peak RSS: {max(r['rss_mb'] for r in all_rows):.0f} MB")
    print("Raw audio buffer: zeroed after every clip (asserted)")

    if segs:
        groups = {"all": all_rows}
        for r in all_rows:
            groups.setdefault(r["condition"], []).append(r)

        print(f"\n{'condition':<11} {'thr':<5} {'precision':<10} {'recall':<8} {'f1':<6} {'windows'}")
        summary_path = out_dir / "summary.csv"
        with open(summary_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["condition", "threshold", "precision", "recall", "f1", "windows"])
            for name, grp_rows in groups.items():
                for thr in THRESHOLDS:
                    p, rc, f1 = prf(grp_rows, thr)
                    w.writerow([name, thr, round(p, 3), round(rc, 3), round(f1, 3), len(grp_rows)])
                    print(f"{name:<11} {thr:<5} {p:<10.3f} {rc:<8.3f} {f1:<6.3f} {len(grp_rows)}")

        print(f"\nSaved {windows_path} and {summary_path}")
    else:
        print(f"\nSaved {windows_path}")


if __name__ == "__main__":
    main()