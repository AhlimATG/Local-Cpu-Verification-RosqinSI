import csv
import random
from pathlib import Path
import numpy as np
import soundfile as sf

SR = 16000
CLIP_DURATION_S = 20.0
OUT_DIR = Path("synth_clips")
LABELS_PATH = Path("synth_labels.csv")

USER_DIR = Path("synth_sources/user_pool")
OTHER_DIR = Path("synth_sources/other_pool")
NOISE_DIR = Path("synth_sources/noise_pool")


def ensure_dirs():
    for d in [OUT_DIR, USER_DIR, OTHER_DIR, NOISE_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_wav_mono(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != SR:
        raise ValueError(f"{path} has sample rate {sr}, expected {SR}. Convert with ffmpeg first.")
    return audio


def extract_chunk(pool: list[np.ndarray], dur_s: float, rng: random.Random) -> np.ndarray:
    target_len = int(dur_s * SR)
    for _ in range(25):
        src = rng.choice(pool)
        if len(src) >= target_len:
            start = rng.randint(0, len(src) - target_len)
            return src[start : start + target_len].copy()
    out = np.zeros(target_len, dtype=np.float32)
    idx = 0
    while idx < target_len:
        src = rng.choice(pool)
        take = min(len(src), target_len - idx)
        out[idx : idx + take] = src[:take]
        idx += take
    return out


def rms_level(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def main():
    ensure_dirs()
    user_files = sorted(USER_DIR.glob("*.wav"))
    other_files = sorted(OTHER_DIR.glob("*.wav"))
    noise_files = sorted(NOISE_DIR.glob("*.wav"))

    if not user_files or not other_files:
        print("Missing source .wav files!")
        print(f"  user_pool .wav count : {len(user_files)} (in {USER_DIR})")
        print(f"  other_pool .wav count: {len(other_files)} (in {OTHER_DIR})")
        print(f"  noise_pool .wav count: {len(noise_files)} (in {NOISE_DIR})")
        print("\nPut 16 kHz mono .wav files into synth_sources/user_pool and synth_sources/other_pool")
        print("(and optional noise .wav files into synth_sources/noise_pool), then run again.")
        return

    user_pool = [load_wav_mono(p) for p in user_files]
    other_pool = [load_wav_mono(p) for p in other_files]
    noise_pool = [load_wav_mono(p) for p in noise_files] if noise_files else []

    rng = random.Random(42)
    conditions = ["clean", "overlap", "noise", "interrupt"]
    rows = []
    num_clips_per_cond = 5
    clip_idx = 1

    for cond in conditions:
        for _ in range(num_clips_per_cond):
            clip_name = f"synth_{clip_idx:02d}.wav"
            total_samples = int(CLIP_DURATION_S * SR)
            mix = np.zeros(total_samples, dtype=np.float32)

            t = 0.5
            while t < CLIP_DURATION_S - 2.5:
                dur = rng.uniform(1.8, 3.6)
                if t + dur > CLIP_DURATION_S - 0.3:
                    dur = CLIP_DURATION_S - 0.3 - t
                if dur < 1.0:
                    break

                speaker = "user" if rng.random() < 0.5 else "other"
                chunk = extract_chunk(user_pool if speaker == "user" else other_pool, dur, rng)
                s_idx = int(t * SR)
                e_idx = s_idx + len(chunk)
                mix[s_idx:e_idx] += chunk
                rows.append((clip_name, round(t, 3), round(t + dur, 3), speaker, cond))

                if cond == "overlap" and rng.random() < 0.65:
                    ov_dur = rng.uniform(1.2, 2.4)
                    ov_start = max(0.0, t + dur - rng.uniform(0.4, 1.0))
                    ov_speaker = "other" if speaker == "user" else "user"
                    ov_chunk = extract_chunk(
                        user_pool if ov_speaker == "user" else other_pool, ov_dur, rng
                    )
                    ov_s = int(ov_start * SR)
                    ov_e = min(total_samples, ov_s + len(ov_chunk))
                    actual_dur = (ov_e - ov_s) / SR
                    if actual_dur >= 0.4:
                        mix[ov_s:ov_e] += ov_chunk[: ov_e - ov_s] * 0.85
                        rows.append(
                            (clip_name, round(ov_start, 3), round(ov_start + actual_dur, 3), ov_speaker, cond)
                        )
                    t = max(t + dur, ov_start + actual_dur) + rng.uniform(0.3, 0.9)
                elif cond == "interrupt" and rng.random() < 0.6:
                    int_dur = rng.uniform(0.6, 1.2)
                    int_start = t + min(0.5, dur * 0.3)
                    int_speaker = "other" if speaker == "user" else "user"
                    int_chunk = extract_chunk(
                        user_pool if int_speaker == "user" else other_pool, int_dur, rng
                    )
                    int_s = int(int_start * SR)
                    int_e = min(total_samples, int_s + len(int_chunk))
                    actual_dur = (int_e - int_s) / SR
                    if actual_dur >= 0.35:
                        mix[int_s:int_e] += int_chunk[: int_e - int_s] * 0.9
                        rows.append(
                            (clip_name, round(int_start, 3), round(int_start + actual_dur, 3), int_speaker, cond)
                        )
                    t = t + dur + rng.uniform(0.3, 0.8)
                else:
                    t = t + dur + rng.uniform(0.35, 1.0)

            if cond == "noise" and noise_pool:
                noise_chunk = extract_chunk(noise_pool, CLIP_DURATION_S, rng)
                speech_rms = rms_level(mix)
                noise_rms = rms_level(noise_chunk)
                if speech_rms > 1e-6 and noise_rms > 1e-6:
                    target_noise_rms = speech_rms / (10 ** (5.0 / 20.0))
                    mix += noise_chunk * (target_noise_rms / noise_rms)

            peak = float(np.max(np.abs(mix)))
            if peak > 0.98:
                mix = mix * (0.98 / peak)

            sf.write(str(OUT_DIR / clip_name), mix, SR)
            clip_idx += 1

    with open(LABELS_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["clip", "start", "end", "speaker", "condition"])
        for r in rows:
            writer.writerow(r)

    print(f"Generated {clip_idx - 1} synthetic clips in {OUT_DIR}/")
    print(f"Wrote {len(rows)} ground-truth segments to {LABELS_PATH}")


if __name__ == "__main__":
    main()
