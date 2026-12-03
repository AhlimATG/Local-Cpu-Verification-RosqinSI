import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    "claude_bundle",
    "paper_assets",
    "paper_figures",
    "pretrained_models",
    "models",
    "clips",
    "synth_clips",
    "llama_cpp",
}


def discover_files(root: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {
        "stage1_summaries": [],
        "phase5_attribution_csvs": [],
        "phase5_summary_jsons": [],
        "phase5_segments_csvs": [],
        "phase6_analysis_jsons": [],
        "phase6_audit_jsons": [],
        "phase6_table_csvs": [],
    }
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted([d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")])
        cur = Path(dirpath)
        for fname in sorted(filenames):
            fpath = cur / fname
            rel_parts = fpath.relative_to(root).parts
            if fname == "summary.csv" and any(
                p == "results" or p.startswith("results_") for p in rel_parts
            ):
                found["stage1_summaries"].append(fpath)
            elif fname == "attribution_results.csv":
                found["phase5_attribution_csvs"].append(fpath)
            elif fname == "summary.json" and any(p.startswith("results_phase5") for p in rel_parts):
                found["phase5_summary_jsons"].append(fpath)
            elif fname == "whisper_segments.csv":
                found["phase5_segments_csvs"].append(fpath)
            elif fname == "results_phase6_analysis.json":
                found["phase6_analysis_jsons"].append(fpath)
            elif fname == "results_phase6_extracted_audit.json":
                found["phase6_audit_jsons"].append(fpath)
            elif fname in {"phase6_summary_table.csv", "phase6_extracted_summary.csv"}:
                found["phase6_table_csvs"].append(fpath)
    return found


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def build_stage1_assets(root: Path, files: list[Path], out_dir: Path) -> list[str]:
    md_sections: list[str] = []
    combined_rows: list[dict] = []

    for path in files:
        run_name = path.parent.name if path.parent != root else "root"
        rows = read_csv(path)
        for r in rows:
            rec = {
                "run_folder": run_name,
                "source_csv": str(path.relative_to(root)).replace("\\", "/"),
                "condition": r.get("condition", ""),
                "threshold": float(r["threshold"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1": float(r["f1"]),
                "windows": int(float(r["windows"])),
            }
            combined_rows.append(rec)

    if not combined_rows:
        return md_sections

    write_csv(
        out_dir / "table_stage1_all_runs.csv",
        ["run_folder", "source_csv", "condition", "threshold", "precision", "recall", "f1", "windows"],
        combined_rows,
    )

    all_rows = [r for r in combined_rows if r["condition"] == "all"]
    table_lines = [[
        r["run_folder"],
        f"{r['threshold']:.1f}",
        f"{r['precision']:.3f}",
        f"{r['recall']:.3f}",
        f"{r['f1']:.3f}",
        str(r["windows"]),
    ] for r in all_rows]

    md_sections.append(
        "## Table 1. Stage 1 Speaker Verification Across Runs (`condition == all`)\n\n"
        + md_table(
            ["Run Folder", "Threshold", "Precision", "Recall", "F1", "Windows"],
            table_lines,
        )
    )

    # Figure 1: Threshold sweep for 'all' across every discovered Stage 1 summary.csv
    run_names = sorted({r["run_folder"] for r in all_rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, metric, title in zip(
        axes,
        ["precision", "recall", "f1"],
        ["Precision ('all')", "Recall ('all')", "F1 ('all')"],
    ):
        for rname in run_names:
            sub = sorted([r for r in all_rows if r["run_folder"] == rname], key=lambda x: x["threshold"])
            ax.plot(
                [s["threshold"] for s in sub],
                [s[metric] for s in sub],
                marker="o",
                linewidth=1.8,
                label=rname,
            )
        ax.set_title(title)
        ax.set_xlabel("Threshold")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Score")
    axes[-1].legend(fontsize=7.5, loc="lower left", frameon=True)
    fig.suptitle("Stage 1 Threshold Sweep Across All Recorded Runs ('all')", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_stage1_all_thresholds.png", dpi=200)
    plt.close(fig)

    # Figure 2: Condition breakdown for synthetic ablation folders that have multiple conditions
    multi_cond_runs = [
        rname
        for rname in run_names
        if len({r["condition"] for r in combined_rows if r["run_folder"] == rname}) > 1
    ]
    if multi_cond_runs:
        conds = ["clean", "overlap", "noise", "interrupt"]
        fig, axes = plt.subplots(1, len(multi_cond_runs), figsize=(4.4 * len(multi_cond_runs), 4.2), sharey=True)
        if len(multi_cond_runs) == 1:
            axes = [axes]
        for ax, rname in zip(axes, multi_cond_runs):
            for c in conds:
                sub = sorted(
                    [r for r in combined_rows if r["run_folder"] == rname and r["condition"] == c],
                    key=lambda x: x["threshold"],
                )
                if sub:
                    ax.plot(
                        [s["threshold"] for s in sub],
                        [s["f1"] for s in sub],
                        marker="o",
                        linewidth=1.6,
                        label=c,
                    )
            ax.set_title(rname, fontsize=9.5)
            ax.set_xlabel("Threshold")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(True, alpha=0.3)
        axes[0].set_ylabel("F1 Score")
        axes[-1].legend(fontsize=8)
        fig.suptitle("Stage 1 F1 by Acoustic Condition Across Runs", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_stage1_conditions_f1.png", dpi=200)
        plt.close(fig)

    return md_sections


def build_phase5_and_phase6_assets(
    root: Path, discovered: dict[str, list[Path]], out_dir: Path
) -> list[str]:
    md_sections: list[str] = []

    # Phase 5 attribution runs
    p5_rows: list[dict] = []
    for path in discovered["phase5_attribution_csvs"]:
        for r in read_csv(path):
            p5_rows.append(
                {
                    "dataset": r.get("dataset", path.parent.name),
                    "clip": r.get("clip", ""),
                    "condition": r.get("condition", ""),
                    "mode": r.get("mode", ""),
                    "parse_status": r.get("parse_status", ""),
                    "llm_ms": float(r["llm_ms"]),
                    "user_commitments_count": int(float(r["user_commitments_count"])),
                    "other_commitments_count": int(float(r["other_commitments_count"])),
                    "unattributed_commitments_count": int(float(r["unattributed_commitments_count"])),
                }
            )

    if p5_rows:
        write_csv(
            out_dir / "table_phase5_all_runs.csv",
            [
                "dataset",
                "clip",
                "condition",
                "mode",
                "parse_status",
                "llm_ms",
                "user_commitments_count",
                "other_commitments_count",
                "unattributed_commitments_count",
            ],
            p5_rows,
        )

        # Dataset x mode summary table from attribution_results.csv
        datasets = sorted({r["dataset"] for r in p5_rows})
        modes = ["untagged", "stage1_tagged", "oracle_tagged"]
        summary_rows: list[dict] = []
        md_rows: list[list[str]] = []
        for ds in datasets:
            for m in modes:
                sub = [r for r in p5_rows if r["dataset"] == ds and r["mode"] == m]
                if not sub:
                    continue
                n = len(sub)
                n_ok = sum(1 for r in sub if r["parse_status"] == "ok")
                n_err = sum(1 for r in sub if r["parse_status"] == "parse_error:JSONDecodeError")
                n_to = sum(1 for r in sub if r["parse_status"] == "timeout_120s")
                mean_ms = np.mean([r["llm_ms"] for r in sub])
                med_ms = np.median([r["llm_ms"] for r in sub])
                u_sum = sum(r["user_commitments_count"] for r in sub)
                o_sum = sum(r["other_commitments_count"] for r in sub)
                a_sum = sum(r["unattributed_commitments_count"] for r in sub)
                rec = {
                    "dataset": ds,
                    "mode": m,
                    "runs": n,
                    "ok": n_ok,
                    "parse_error": n_err,
                    "timeout_120s": n_to,
                    "mean_llm_ms": round(float(mean_ms), 1),
                    "median_llm_ms": round(float(med_ms), 1),
                    "user_commitments_count_sum": u_sum,
                    "other_commitments_count_sum": o_sum,
                    "unattributed_commitments_count_sum": a_sum,
                }
                summary_rows.append(rec)
                md_rows.append([
                    ds,
                    m,
                    str(n),
                    str(n_ok),
                    str(n_err),
                    str(n_to),
                    f"{mean_ms:.1f}",
                    f"{med_ms:.1f}",
                    f"{u_sum}/{o_sum}/{a_sum}",
                ])

        write_csv(
            out_dir / "table_phase5_summary_by_dataset_mode.csv",
            list(summary_rows[0].keys()),
            summary_rows,
        )
        md_sections.append(
            "## Table 2. Phase 5 Attribution Runs and Latency by Dataset and Mode\n\n"
            + md_table(
                [
                    "Dataset",
                    "Mode",
                    "Runs",
                    "OK",
                    "ParseError",
                    "Timeout120s",
                    "Mean ms",
                    "Median ms",
                    "U/O/Unattr Sum",
                ],
                md_rows,
            )
        )

        # Figure 3: Phase 5 parse_status & latency distribution
        fig, (ax_st, ax_lat) = plt.subplots(1, 2, figsize=(12.5, 4.5))
        statuses = sorted({r["parse_status"] for r in p5_rows})
        x = np.arange(len(datasets))
        w = 0.8 / max(1, len(statuses))
        for idx, st in enumerate(statuses):
            vals = [sum(1 for r in p5_rows if r["dataset"] == ds and r["parse_status"] == st) for ds in datasets]
            offset = (idx - (len(statuses) - 1) / 2.0) * w
            bars = ax_st.bar(x + offset, vals, width=w, label=st)
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax_st.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{int(h)}", ha="center", va="bottom", fontsize=8)
        ax_st.set_xticks(x)
        ax_st.set_xticklabels(datasets)
        ax_st.set_ylabel("Run Count")
        ax_st.set_title("Phase 5 Parse Status by Dataset")
        ax_st.grid(True, axis="y", alpha=0.3)
        ax_st.legend(fontsize=8)

        box_data = []
        box_labels = []
        for ds in datasets:
            for m in modes:
                vals_s = [r["llm_ms"] / 1000.0 for r in p5_rows if r["dataset"] == ds and r["mode"] == m]
                if vals_s:
                    box_data.append(vals_s)
                    box_labels.append(f"{ds[:4]}_{m[:6]}")
        ax_lat.boxplot(box_data, tick_labels=box_labels, showfliers=True)
        ax_lat.set_yscale("log")
        ax_lat.set_ylabel("LLM Latency (s, log scale)")
        ax_lat.set_title("Phase 5 Per-Run LLM Latency by Dataset and Mode")
        ax_lat.tick_params(axis="x", rotation=25)
        ax_lat.grid(True, axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(out_dir / "fig3_phase5_status_latency.png", dpi=200)
        plt.close(fig)

    # Phase 5 segment tag agreement from whisper_segments.csv
    seg_rows: list[dict] = []
    for path in discovered["phase5_segments_csvs"]:
        for r in read_csv(path):
            seg_rows.append(
                {
                    "dataset": r.get("dataset", path.parent.name),
                    "clip": r.get("clip", ""),
                    "stage1_speaker": r.get("stage1_speaker", ""),
                    "oracle_speaker": r.get("oracle_speaker", ""),
                }
            )

    if seg_rows:
        seg_md: list[list[str]] = []
        for ds in sorted({r["dataset"] for r in seg_rows}):
            sub = [r for r in seg_rows if r["dataset"] == ds]
            comp = [
                r
                for r in sub
                if r["stage1_speaker"] in {"USER", "OTHER"} and r["oracle_speaker"] in {"USER", "OTHER"}
            ]
            agree = sum(1 for r in comp if r["stage1_speaker"] == r["oracle_speaker"])
            rate = (agree / len(comp)) if comp else 0.0
            seg_md.append([ds, str(len(sub)), str(len(comp)), str(agree), f"{rate:.4f}"])
        md_sections.append(
            "## Table 3. Stage 1 vs. Oracle Whisper Segment Speaker Agreement\n\n"
            + md_table(
                ["Dataset", "Total Segments", "Comparable (USER/OTHER)", "Agreements", "Agreement Rate"],
                seg_md,
            )
        )

    # Phase 6 audit tables and chart
    for p6_csv in discovered["phase6_table_csvs"]:
        rows = read_csv(p6_csv)
        if not rows:
            continue
        headers = list(rows[0].keys())
        md_sections.append(
            f"## Table from `{p6_csv.relative_to(root).as_posix()}`\n\n"
            + md_table(headers, [[r.get(h, "") for h in headers] for r in rows])
        )

    if discovered["phase6_audit_jsons"]:
        audit_data = json.loads(discovered["phase6_audit_jsons"][0].read_text(encoding="utf-8"))
        ds_map = audit_data.get("datasets", {})
        if ds_map:
            modes = ["untagged", "stage1_tagged", "oracle_tagged"]
            fig, axes = plt.subplots(1, len(ds_map), figsize=(6.2 * len(ds_map), 4.2), sharey=True)
            if len(ds_map) == 1:
                axes = [axes]
            for ax, (ds_name, m_dict) in zip(axes, ds_map.items()):
                x = np.arange(len(modes))
                w = 0.2
                rec_ok = [m_dict.get(m, {}).get("recorded_ok", 0) for m in modes]
                post_v = [m_dict.get(m, {}).get("post_transcript_valid_json_objects", 0) for m in modes]
                tp_u = [m_dict.get(m, {}).get("extracted_exact_tp_user", 0) for m in modes]
                tp_o = [m_dict.get(m, {}).get("extracted_exact_tp_other", 0) for m in modes]
                ax.bar(x - 1.5 * w, rec_ok, width=w, label="recorded_ok")
                ax.bar(x - 0.5 * w, post_v, width=w, label="post_transcript_valid_json")
                ax.bar(x + 0.5 * w, tp_u, width=w, label="exact_tp_user")
                ax.bar(x + 1.5 * w, tp_o, width=w, label="exact_tp_other")
                ax.set_xticks(x)
                ax.set_xticklabels(modes)
                ax.set_title(ds_name)
                ax.grid(True, axis="y", alpha=0.3)
            axes[0].set_ylabel("Count")
            axes[-1].legend(fontsize=8)
            fig.suptitle("Phase 6 Audit: Recorded OK vs. Post-Transcript JSON vs. Exact TP", fontsize=12)
            fig.tight_layout()
            fig.savefig(out_dir / "fig4_phase6_audit_counts.png", dpi=200)
            plt.close(fig)

    return md_sections


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan workspace and generate paper tables and plots.")
    parser.add_argument("--root", type=Path, default=Path("."), help="Workspace root directory")
    parser.add_argument("--out", type=Path, default=Path("paper_assets"), help="Output directory")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_files(root)
    inventory_report = {k: [str(p.relative_to(root)).replace("\\", "/") for p in v] for k, v in discovered.items()}
    (out_dir / "discovered_files.json").write_text(json.dumps(inventory_report, indent=2), encoding="utf-8")

    md_parts = ["# Verified Paper Tables (Generated from Local Repository Files)\n"]
    md_parts.extend(build_stage1_assets(root, discovered["stage1_summaries"], out_dir))
    md_parts.extend(build_phase5_and_phase6_assets(root, discovered, out_dir))

    (out_dir / "paper_tables.md").write_text("\n\n".join(md_parts) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "discovered_counts": {k: len(v) for k, v in discovered.items()}}, indent=2))


if __name__ == "__main__":
    main()