import csv
import json
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parent
LLAMA_CLI = ROOT / "llama_cpp" / "llama-cli.exe"
MODEL_PATH = ROOT / "models" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

WHISPER_MODEL_SIZE = "base"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"


def load_interval_labels(csv_path: Path) -> dict[str, list[tuple[float, float, str, str]]]:
    by_clip: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_clip[row["clip"].strip()].append(
                (
                    float(row["start"]),
                    float(row["end"]),
                    row["speaker"].strip().lower(),
                    row["condition"].strip(),
                )
            )
    return by_clip


def load_stage1_windows(csv_path: Path) -> dict[str, list[dict[str, float | str]]]:
    by_clip: dict[str, list[dict[str, float | str]]] = defaultdict(list)
    if not csv_path.exists():
        return by_clip
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            by_clip[row["clip"].strip()].append(
                {
                    "t_start": float(row["t_start"]),
                    "sim": float(row["sim"]),
                    "user_frac": float(row["user_frac"]),
                    "other_frac": float(row["other_frac"]),
                    "condition": row.get("condition", "").strip(),
                }
            )
    for rows in by_clip.values():
        rows.sort(key=lambda r: float(r["t_start"]))
    return by_clip


def infer_window_step(windows: list[dict[str, float | str]]) -> float:
    if len(windows) < 2:
        return 1.0
    diffs = [
        float(windows[i + 1]["t_start"]) - float(windows[i]["t_start"])
        for i in range(len(windows) - 1)
        if float(windows[i + 1]["t_start"]) > float(windows[i]["t_start"])
    ]
    return min(diffs) if diffs else 1.0


def predict_speaker_stage1(
    mid_t: float,
    windows: list[dict[str, float | str]],
    step: float,
) -> str:
    if not windows:
        return "UNKNOWN"
    active = [
        w
        for w in windows
        if float(w["t_start"]) - 1e-6 <= mid_t < float(w["t_start"]) + step + 1e-6
    ]
    if not active:
        best = min(windows, key=lambda w: abs((float(w["t_start"]) + step / 2.0) - mid_t))
        active = [best]
    u_score = sum(float(w["user_frac"]) for w in active)
    o_score = sum(float(w["other_frac"]) for w in active)
    if u_score == 0.0 and o_score == 0.0:
        return "UNKNOWN"
    return "USER" if u_score >= o_score else "OTHER"


def predict_speaker_oracle(
    start_t: float,
    end_t: float,
    intervals: list[tuple[float, float, str, str]],
) -> str:
    mid_t = 0.5 * (start_t + end_t)
    for s, e, spk, _ in intervals:
        if s <= mid_t <= e:
            return "USER" if spk == "user" else "OTHER"
    best_overlap = 0.0
    best_spk = "UNKNOWN"
    for s, e, spk, _ in intervals:
        ov = max(0.0, min(end_t, e) - max(start_t, s))
        if ov > best_overlap:
            best_overlap = ov
            best_spk = "USER" if spk == "user" else "OTHER"
    return best_spk


def format_transcript(segments: list[dict], mode: str) -> str:
    lines: list[str] = []
    for seg in segments:
        txt = seg["text"].strip()
        if not txt:
            continue
        if mode == "untagged":
            lines.append(txt)
        elif mode == "stage1_tagged":
            lines.append(f"[{seg['stage1_speaker']}] {txt}")
        elif mode == "oracle_tagged":
            lines.append(f"[{seg['oracle_speaker']}] {txt}")
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return "\n".join(lines)


def build_prompt(transcript_text: str, mode: str) -> str:
    tag_note = (
        "Lines prefixed with [USER] were spoken by the enrolled user; lines prefixed with [OTHER] were spoken by another speaker."
        if mode != "untagged"
        else "Speaker tags are NOT provided; infer speaker commitments only if explicitly stated in the text."
    )
    return (
        "You are extracting explicit commitments from a conversation transcript.\n"
        f"{tag_note}\n"
        "Return ONLY valid JSON with this exact schem<REDACTED_PATH>/n"
        '{"user_commitments": ["..."], "other_commitments": ["..."], "unattributed_commitments": ["..."]}\n'
        "Use [] if none exist. Do not include markdown fences or extra commentary.\n\n"
        "Transcrip<REDACTED_PATH>/n"
        f"{transcript_text}\n\n"
        "JSON:"
    )


def parse_json_response(raw_text: str) -> tuple[dict[str, list[str]] | None, str]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    candidate = match.group(0) if match else cleaned
    try:
        parsed = json.loads(candidate)
        if not isinstance(parsed, dict):
            return None, "not_a_json_object"
        out = {
            "user_commitments": [str(x).strip() for x in parsed.get("user_commitments", []) if str(x).strip()],
            "other_commitments": [str(x).strip() for x in parsed.get("other_commitments", []) if str(x).strip()],
            "unattributed_commitments": [
                str(x).strip() for x in parsed.get("unattributed_commitments", []) if str(x).strip()
            ],
        }
        return out, "ok"
    except Exception as exc:
        return None, f"parse_error:{type(exc).__name__}"


def run_llama_attribution(prompt: str) -> tuple[str, dict[str, list[str]] | None, str, float]:
    cmd = [
        str(LLAMA_CLI),
        "-m",
        str(MODEL_PATH),
        "-t",
        "4",
        "-p",
        prompt,
        "--no-display-prompt",
        "--simple-io",
        "--single-turn",
        "-n",
        "256",
        "--temp",
        "0.0",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        partial = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return partial.strip(), None, "timeout_120s", elapsed_ms

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout.strip()
    if proc.returncode != 0:
        return stdout, None, f"cli_rc_{proc.returncode}", elapsed_ms
    parsed, status = parse_json_response(stdout)
    return stdout, parsed, status, elapsed_ms

def process_dataset(
    name: str,
    clips_dir: Path,
    labels_csv: Path,
    windows_csv: Path,
    out_dir: Path,
    whisper: WhisperModel,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    intervals_by_clip = load_interval_labels(labels_csv)
    windows_by_clip = load_stage1_windows(windows_csv)

    clip_names = sorted(intervals_by_clip.keys())
    segment_rows: list[dict] = []
    transcript_records: list[dict] = []
    attribution_rows: list[dict] = []
    attribution_outputs: list[dict] = []

    modes = ["untagged", "stage1_tagged", "oracle_tagged"]
    mode_stats = {
        m: {
            "runs": 0,
            "valid_json": 0,
            "user_commitments": 0,
            "other_commitments": 0,
            "unattributed_commitments": 0,
            "total_llm_ms": 0.0,
        }
        for m in modes
    }

    total_seg_count = 0
    stage1_agreements = 0
    stage1_comparable = 0

    for clip_name in clip_names:
        wav_path = clips_dir / clip_name
        if not wav_path.exists():
            raise FileNotFoundError(f"Missing clip file: {wav_path}")

        intervals = intervals_by_clip[clip_name]
        condition = intervals[0][3] if intervals else ""
        wins = windows_by_clip.get(clip_name, [])
        step = infer_window_step(wins)

        segs_iter, _ = whisper.transcribe(
            str(wav_path),
            beam_size=5,
            vad_filter=False,
        )

        clip_segments: list[dict] = []
        for idx, s in enumerate(segs_iter):
            txt = s.text.strip()
            if not txt:
                continue
            start_t = round(float(s.start), 3)
            end_t = round(float(s.end), 3)
            mid_t = 0.5 * (start_t + end_t)
            st1_spk = predict_speaker_stage1(mid_t, wins, step)
            ora_spk = predict_speaker_oracle(start_t, end_t, intervals)

            total_seg_count += 1
            if st1_spk in ("USER", "OTHER") and ora_spk in ("USER", "OTHER"):
                stage1_comparable += 1
                if st1_spk == ora_spk:
                    stage1_agreements += 1

            seg_rec = {
                "dataset": name,
                "clip": clip_name,
                "condition": condition,
                "seg_idx": idx,
                "start": start_t,
                "end": end_t,
                "stage1_speaker": st1_spk,
                "oracle_speaker": ora_spk,
                "text": txt,
            }
            clip_segments.append(seg_rec)
            segment_rows.append(seg_rec)

        untagged_txt = format_transcript(clip_segments, "untagged")
        stage1_txt = format_transcript(clip_segments, "stage1_tagged")
        oracle_txt = format_transcript(clip_segments, "oracle_tagged")

        transcript_records.append(
            {
                "dataset": name,
                "clip": clip_name,
                "condition": condition,
                "num_segments": len(clip_segments),
                "untagged": untagged_txt,
                "stage1_tagged": stage1_txt,
                "oracle_tagged": oracle_txt,
            }
        )

        mode_text_map = {
            "untagged": untagged_txt,
            "stage1_tagged": stage1_txt,
            "oracle_tagged": oracle_txt,
        }

        for mode in modes:
            prompt = build_prompt(mode_text_map[mode], mode)
            raw_out, parsed, parse_status, elapsed_ms = run_llama_attribution(prompt)

            u_cnt = len(parsed["user_commitments"]) if parsed else 0
            o_cnt = len(parsed["other_commitments"]) if parsed else 0
            a_cnt = len(parsed["unattributed_commitments"]) if parsed else 0

            st = mode_stats[mode]
            st["runs"] += 1
            st["total_llm_ms"] += elapsed_ms
            if parsed is not None:
                st["valid_json"] += 1
                st["user_commitments"] += u_cnt
                st["other_commitments"] += o_cnt
                st["unattributed_commitments"] += a_cnt

            row = {
                "dataset": name,
                "clip": clip_name,
                "condition": condition,
                "mode": mode,
                "parse_status": parse_status,
                "llm_ms": round(elapsed_ms, 1),
                "user_commitments_count": u_cnt,
                "other_commitments_count": o_cnt,
                "unattributed_commitments_count": a_cnt,
            }
            attribution_rows.append(row)
            attribution_outputs.append(
                {
                    **row,
                    "parsed": parsed,
                    "raw_output": raw_out,
                }
            )

    # Write whisper_segments.csv
    with (out_dir / "whisper_segments.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "dataset",
            "clip",
            "condition",
            "seg_idx",
            "start",
            "end",
            "stage1_speaker",
            "oracle_speaker",
            "text",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(segment_rows)

    # Write transcripts.jsonl
    with (out_dir / "transcripts.jsonl").open("w", encoding="utf-8") as f:
        for rec in transcript_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Write attribution_results.csv
    with (out_dir / "attribution_results.csv").open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "dataset",
            "clip",
            "condition",
            "mode",
            "parse_status",
            "llm_ms",
            "user_commitments_count",
            "other_commitments_count",
            "unattributed_commitments_count",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(attribution_rows)

    # Write attribution_outputs.jsonl
    with (out_dir / "attribution_outputs.jsonl").open("w", encoding="utf-8") as f:
        for rec in attribution_outputs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tag_agreement_rate = (
        round(stage1_agreements / stage1_comparable, 4) if stage1_comparable else None
    )

    mode_summaries = {}
    for m, st in mode_stats.items():
        runs = st["runs"]
        mode_summaries[m] = {
            "runs": runs,
            "valid_json_runs": st["valid_json"],
            "user_commitments": st["user_commitments"],
            "other_commitments": st["other_commitments"],
            "unattributed_commitments": st["unattributed_commitments"],
            "mean_llm_ms": round(st["total_llm_ms"] / runs, 1) if runs else 0.0,
        }

    summary = {
        "dataset": name,
        "whisper_model": WHISPER_MODEL_SIZE,
        "llm_model": MODEL_PATH.name,
        "clips_evaluated": len(clip_names),
        "whisper_segments": total_seg_count,
        "stage1_vs_oracle_segment_tag_agreement": tag_agreement_rate,
        "stage1_comparable_segments": stage1_comparable,
        "modes": mode_summaries,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# Phase 5 Summary — {name}",
        "",
        f"- Clips evaluated: **{len(clip_names)}**",
        f"- Whisper (`{WHISPER_MODEL_SIZE}`, `{WHISPER_COMPUTE_TYPE}`) segments: **{total_seg_count}**",
        f"- Stage 1 vs. Oracle segment speaker-tag agreement: **{tag_agreement_rate}** ({stage1_agreements}/{stage1_comparable})",
        f"- Local LLM: `{MODEL_PATH.name}` via `llama-cli.exe`",
        "",
        "| Mode | Valid JSON Runs | USER Commitments | OTHER Commitments | Unattributed | Mean LLM Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in modes:
        ms = mode_summaries[m]
        md_lines.append(
            f"| `{m}` | {ms['valid_json_runs']}/{ms['runs']} | {ms['user_commitments']} | "
            f"{ms['other_commitments']} | {ms['unattributed_commitments']} | {ms['mean_llm_ms']} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return summary


def main() -> None:
    if not LLAMA_CLI.exists():
        raise FileNotFoundError(f"Missing llama-cli.exe at {LLAMA_CLI}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing GGUF model at {MODEL_PATH}")

    whisper = WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )

    real_summary = process_dataset(
        name="real_recordings",
        clips_dir=ROOT / "clips",
        labels_csv=ROOT / "labels.csv",
        windows_csv=ROOT / "results_real_baseline" / "windows.csv",
        out_dir=ROOT / "results_phase5_real",
        whisper=whisper,
    )

    synth_summary = process_dataset(
        name="synthetic_benchmark",
        clips_dir=ROOT / "synth_clips",
        labels_csv=ROOT / "synth_labels.csv",
        windows_csv=ROOT / "results" / "windows.csv",
        out_dir=ROOT / "results_phase5_synth",
        whisper=whisper,
    )

    print("=== REAL SUMMARY ===")
    print(json.dumps(real_summary, indent=2))
    print("=== SYNTH SUMMARY ===")
    print(json.dumps(synth_summary, indent=2))


if __name__ == "__main__":
    main()