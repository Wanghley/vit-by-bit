"""Run PDF-aligned experiments and save console output, metrics, and key artifacts."""

import argparse
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "experiments"
METRIC_PATTERNS = (
    re.compile(r"^\s*(float|Q4\.12|INT8)\s+accuracy\s*:\s*([\d.]+)%"),
    re.compile(r"^\s*latency_single_image\s*=\s*(\d+)\s*cycles"),
    re.compile(r"^\s*cycles_between_results\s*=\s*([\d.]+)(?:\s*cycles)?\s*$"),
    re.compile(r"^\s*RESULT:\s*(PASS|FAIL)\b"),
)


def project_mask(value):
    supplied = Path(value).expanduser()
    name = supplied.stem if supplied.suffix.lower() == ".txt" else supplied.name
    expected = ROOT / "head_masks" / f"{name}.txt"
    if not expected.is_file():
        raise ValueError(f"no head mask head_masks/{name}.txt")
    if supplied.is_file() and supplied.resolve() != expected.resolve():
        raise ValueError("use a mask stored in this project's head_masks/ directory")
    return name


def add_common_options(parser, include_mask=True):
    parser.add_argument("--checkpoint", default="ViT_model.pt", help="checkpoint name or path")
    if include_mask:
        parser.add_argument("--mask", default="keep_all", help="head mask name in head_masks/")
    parser.add_argument("--label", default=None, help="optional display name for summary tables")
    parser.add_argument("--samples", type=int, default=20, help="images used by RTL simulation")
    parser.add_argument("--eval-samples", type=int, default=10000, help="test images used for accuracy")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="parent folder for timestamped run records")


def make_parser():
    parser = argparse.ArgumentParser(
        description="Run baseline, pruning, and INT8 workflows while saving all terminal output."
    )
    commands = parser.add_subparsers(dest="experiment", required=True)
    commands.add_parser("list", help="list available experiment workflows")

    table = commands.add_parser("table", help="aggregate saved runs into a comparison table")
    table.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                       help="parent folder containing timestamped run records")
    table.add_argument("--all", action="store_true",
                       help="include duplicates and runs with fewer than 10000 eval samples")
    table.add_argument("--min-acc", type=float, default=None,
                       help="only include rows with accuracy >= this percentage (e.g. 98.5)")
    table.add_argument("--sort", choices=("latency", "accuracy", "time"), default="latency",
                       help="row ordering: latency (slowest->fastest), accuracy, or time")
    table.add_argument("--write", action="store_true",
                       help="write leaderboard.md and leaderboard.csv into --output-dir")

    baseline = commands.add_parser("baseline", help="run the 16-bit baseline")
    add_common_options(baseline)

    pruning = commands.add_parser(
        "pruning",
        help="rank heads (or use an existing --mask) and measure 16-bit performance",
    )
    add_common_options(pruning, include_mask=False)
    pruning.add_argument("--mask", default=None,
                         help="optional existing head mask in head_masks/ (skips head_pruning.py)")
    pruning.add_argument("--prune", type=int, default=4, help="number of heads to remove (1-24)")
    pruning.add_argument("--fine-tune", action="store_true", help="also fine-tune and measure the pruned model")
    pruning.add_argument("--epochs", type=int, default=3, help="fine-tuning epochs")
    pruning.add_argument("--batch-size", type=int, default=256)

    for name, help_text in (
        ("quantization", "calibrate, evaluate, and simulate INT8"),
        ("combined", "compare 16-bit and INT8 for one mask"),
    ):
        command = commands.add_parser(name, help=help_text)
        add_common_options(command)
        command.add_argument("--weights", choices=("per-channel", "per-tensor", "both"),
                             default="per-channel", help="INT8 weight-scale variants")
        command.add_argument("--calib-batches", type=int, default=8,
                             help="training batches used for activation calibration")
    return parser


def slugify(value):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-._")
    return cleaned or "run"


def build_run_folder(args, started):
    output_root = args.output_dir.expanduser().resolve()
    category_dir = output_root / args.experiment

    mask = (args.mask or f"prune{args.prune}") if args.experiment == "pruning" else args.mask
    parts = [slugify(mask)]

    if args.experiment == "pruning" and args.fine_tune:
        parts.append(f"ft{args.epochs}ep")
    if args.experiment in ("quantization", "combined"):
        parts.append(slugify(args.weights))
        if args.calib_batches != 8:
            parts.append(f"calib{args.calib_batches}")

    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.name != "ViT_model.pt":
        parts.append(f"ckpt-{slugify(checkpoint_path.stem)}")
    if args.eval_samples != 10000:
        parts.append(f"eval{args.eval_samples}")
    if args.samples != 20:
        parts.append(f"sim{args.samples}")
    if args.label:
        parts.append(slugify(args.label))

    timestamp = started.strftime("%Y%m%dT%H%M%SZ")
    base_name = f"{'_'.join(parts)}_{timestamp}"
    folder = category_dir / base_name
    suffix = 2
    while folder.exists():
        folder = category_dir / f"{base_name}_{suffix}"
        suffix += 1
    return folder, str(folder.relative_to(output_root))


class ExperimentRun:
    def __init__(self, args):
        started = datetime.now(timezone.utc)
        self.folder, run_id = build_run_folder(args, started)
        self.artifacts = self.folder / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=False)
        self.console_path = self.folder / "console.log"
        self.manifest_path = self.folder / "run.json"
        self.steps = []
        self.manifest = {
            "run_id": run_id,
            "experiment": args.experiment,
            "status": "running",
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": None,
            "parameters": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "steps": self.steps,
        }
        self._save_manifest()

    def _save_manifest(self):
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.manifest_path)

    @staticmethod
    def _metrics(line, values):
        match = METRIC_PATTERNS[0].search(line)
        if match:
            name = match.group(1).lower().replace(".", "_")
            values[f"{name}_accuracy_percent"] = float(match.group(2))
            return
        match = METRIC_PATTERNS[1].search(line)
        if match:
            values["latency_single_image_cycles"] = int(match.group(1))
            return
        match = METRIC_PATTERNS[2].search(line)
        if match:
            values["cycles_between_results"] = float(match.group(1))
            return
        match = METRIC_PATTERNS[3].search(line)
        if match:
            values["simulation_result"] = match.group(1)

    def run(self, label, command):
        command = [str(value) for value in command]
        step = {
            "name": label,
            "command": shlex.join(command),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "return_code": None,
            "metrics": {},
        }
        self.steps.append(step)
        self._save_manifest()
        header = f"\n{'=' * 76}\n{label}\n$ {shlex.join(command)}\n{'=' * 76}\n"
        print(header, end="", flush=True)
        with self.console_path.open("a", encoding="utf-8") as log:
            log.write(header)
            log.flush()
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                self._metrics(line, step["metrics"])
            return_code = process.wait()
        step["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        step["return_code"] = return_code
        self._save_manifest()
        if return_code:
            raise subprocess.CalledProcessError(return_code, command)

    def preserve(self, source, relative_destination):
        source = Path(source)
        if not source.is_file():
            return
        destination = self.artifacts / relative_destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    def finish(self, status):
        self.manifest["status"] = status
        self.manifest["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._save_manifest()
        metric_columns = (
            "float_accuracy_percent", "q4_12_accuracy_percent", "int8_accuracy_percent",
            "latency_single_image_cycles", "cycles_between_results", "simulation_result",
        )
        with (self.folder / "summary.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=("step", *metric_columns))
            writer.writeheader()
            for step in self.steps:
                if step["metrics"]:
                    writer.writerow({"step": step["name"], **step["metrics"]})


def python_script(name, *arguments):
    return [sys.executable, "-u", str(ROOT / "python" / name), *map(str, arguments)]


def measure_16bit(run, mask, checkpoint, samples, eval_samples):
    run.run("Exporting checkpoint weights",
            python_script("export_float_weights.py", "--checkpoint", checkpoint))
    run.run("Exporting 16-bit simulation data",
            python_script("export_rtl_data.py", "--samples", samples, "--cases", mask))
    run.run("Evaluating float and Q4.12 accuracy",
            python_script("eval_fixed.py", "--case", mask, "--samples", eval_samples))
    run.run("Simulating 16-bit hardware", ["bash", ROOT / "run_sim.sh", mask])


def scale_variants(selection):
    return ("per-channel", "per-tensor") if selection == "both" else (selection,)


def measure_int8(run, args, mask, variant):
    scales = run.artifacts / "quantization" / f"scales_{variant}.npz"
    scales.parent.mkdir(parents=True, exist_ok=True)
    options = ["--checkpoint", args.checkpoint, "--out", scales, "--calib_batches", args.calib_batches]
    if variant == "per-tensor":
        options.append("--per_tensor_weights")
    run.run(f"Calibrating INT8 scales ({variant})", python_script("quantize_ptq.py", *options))
    run.run(f"Evaluating INT8 accuracy ({variant})",
            python_script("eval_fixed.py", "--case", mask, "--samples", args.eval_samples, "--int8", scales))
    export_command = python_script(
        "export_rtl_data.py", "--samples", args.samples, "--cases", mask, "--int8", scales
    )
    run.run(f"Exporting INT8 data ({variant})", export_command)
    if not (ROOT / "data" / "int8" / "source.txt").is_file() or not (
        ROOT / "data" / "int8" / mask / "golden_logits.txt"
    ).is_file():
        run.run(f"Refreshing INT8 data before simulation ({variant})", export_command)
    if not (ROOT / "data" / "int8" / "source.txt").is_file():
        raise FileNotFoundError("INT8 export completed without data/int8/source.txt")
    run.run(f"Simulating INT8 hardware ({variant})", ["bash", ROOT / "run_sim.sh", "--int8", mask])


def run_pruning(run, args):
    if args.mask:
        mask = args.mask
        mask_path = ROOT / "head_masks" / f"{mask}.txt"
        run.preserve(mask_path, Path("pruning") / mask_path.name)
    else:
        mask = f"prune{args.prune}"
        mask_path = ROOT / "head_masks" / f"{mask}.txt"
        if mask_path.exists():
            run.preserve(mask_path, Path("pruning") / f"previous_{mask}.txt")
        run.run(f"Ranking heads and creating {mask}",
                python_script("head_pruning.py", "--checkpoint", args.checkpoint,
                              "--prune", args.prune, "--batch_size", args.batch_size))
        run.preserve(ROOT / "results" / "head_importance.csv", Path("pruning") / "head_importance.csv")
        run.preserve(ROOT / "results" / "head_pruning.csv", Path("pruning") / "head_pruning.csv")
        run.preserve(mask_path, Path("pruning") / mask_path.name)
    measure_16bit(run, mask, args.checkpoint, args.samples, args.eval_samples)
    if args.fine_tune:
        tuned = run.artifacts / "checkpoints" / f"ViT_model_ft_{mask}.pt"
        tuned.parent.mkdir(parents=True, exist_ok=True)
        run.run(f"Fine-tuning {mask}",
                python_script("finetune.py", "--mask", mask, "--checkpoint", args.checkpoint,
                              "--out_checkpoint", tuned, "--epochs", args.epochs,
                              "--batch_size", args.batch_size))
        measure_16bit(run, mask, tuned, args.samples, args.eval_samples)


STEP_BANNER_RE = re.compile(
    r"(?:^|\n)={76}\n([^\n]+)\n\$ ([^\n]+)\n={76}\n"
)


def parse_console_sections(console_path):
    text = console_path.read_text(encoding="utf-8", errors="replace")
    matches = list(STEP_BANNER_RE.finditer(text))
    sections = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections.append((match.group(1).strip(), match.group(2).strip(), text[body_start:body_end]))
    return sections


def parse_section_metrics(body):
    metrics = {}
    for line in body.splitlines():
        ExperimentRun._metrics(line, metrics)
        match = re.match(r"^\s*case=(\S+)\s+samples=(\d+)\s*$", line)
        if match:
            metrics["case"] = match.group(1)
            metrics["eval_samples"] = int(match.group(2))
        match = re.match(r"^\s*weights of (.+?)\s*$", line)
        if match:
            metrics["weights_source"] = match.group(1)
        match = re.match(r"^\s*build\s*=\s*(\S+)", line)
        if match:
            metrics["build"] = match.group(1)
        match = re.match(r"^\s*case\s*=\s*(\S+)\s+images\s*=\s*(\d+)", line)
        if match:
            metrics["sim_case"] = match.group(1)
            metrics["sim_images"] = int(match.group(2))
        match = re.match(r"^\s*head mask\s*=\s*([01 ]+?)\s+\(", line)
        if match:
            bits = match.group(1).replace(" ", "")
            metrics["kept_heads"] = bits.count("1")
    return metrics


def default_design_name(mask, build, variant, fine_tuned, custom_label=None):
    if custom_label:
        suffix = []
        if fine_tuned and "fine-tune" not in custom_label.lower() and "ft" not in custom_label.lower():
            suffix.append("fine-tuned")
        if build == "LINEAR_INT8" and "int8" not in custom_label.lower():
            suffix.append(f"INT8 {variant}" if variant else "INT8")
        return f"{custom_label} ({', '.join(suffix)})" if suffix else custom_label
    if mask == "keep_all" and build == "16-bit" and not fine_tuned:
        return "Original"
    parts = []
    if mask != "keep_all":
        parts.append(mask)
    if fine_tuned:
        parts.append("fine-tuned")
    if build == "LINEAR_INT8":
        parts.append(f"INT8 ({variant})" if variant else "INT8")
    else:
        parts.append("16-bit")
    return " + ".join(parts)


def collect_records(output_dir):
    output_dir = Path(output_dir).expanduser().resolve()
    if not output_dir.is_dir():
        return []
    manifests = []
    for manifest_path in output_dir.rglob("run.json"):
        run_dir = manifest_path.parent
        console_path = run_dir / "console.log"
        if not console_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sort_key = (manifest.get("started_at") or "", str(run_dir.relative_to(output_dir)))
        manifests.append((sort_key, run_dir, manifest, console_path))

    records = []
    for _sort_key, run_dir, manifest, console_path in sorted(manifests, key=lambda item: item[0]):
        params = manifest.get("parameters", {})
        custom_label = params.get("label")
        run_id = str(run_dir.relative_to(output_dir))
        sections = parse_console_sections(console_path)

        checkpoint_arg = str(params.get("checkpoint", ""))
        fine_tuned = Path(checkpoint_arg).name != "ViT_model.pt" and bool(checkpoint_arg)
        pending_eval = None
        for label, _command, body in sections:
            if label.startswith("Fine-tuning"):
                fine_tuned = True
                continue
            metrics = parse_section_metrics(body)
            if label.startswith("Evaluating "):
                variant = None
                variant_match = re.search(r"\((per-channel|per-tensor)\)", label)
                if variant_match:
                    variant = variant_match.group(1)
                pending_eval = (metrics, variant)
                continue
            if label.startswith("Simulating "):
                eval_metrics, eval_variant = pending_eval or ({}, None)
                pending_eval = None
                build = metrics.get("build", "LINEAR_INT8" if "INT8" in label else "16-bit")
                variant = eval_variant
                if variant is None:
                    variant_match = re.search(r"\((per-channel|per-tensor)\)", label)
                    if variant_match:
                        variant = variant_match.group(1)
                mask = metrics.get("sim_case") or eval_metrics.get("case") or params.get("mask") or "unknown"
                if build == "LINEAR_INT8":
                    accuracy = eval_metrics.get("int8_accuracy_percent")
                else:
                    accuracy = eval_metrics.get("q4_12_accuracy_percent")
                latency = metrics.get("latency_single_image_cycles")
                cbr = metrics.get("cycles_between_results")
                if accuracy is None or latency is None or cbr is None:
                    continue
                eval_samples = eval_metrics.get("eval_samples", params.get("eval_samples"))
                records.append({
                    "run_id": run_id,
                    "started_at": manifest.get("started_at") or "",
                    "design": default_design_name(mask, build, variant, fine_tuned, custom_label),
                    "mask": mask,
                    "kept_heads": metrics.get("kept_heads", ""),
                    "build": build,
                    "weights": variant or "Q4.12",
                    "fine_tuned": fine_tuned,
                    "checkpoint": eval_metrics.get("weights_source", params.get("checkpoint", "")),
                    "eval_samples": eval_samples,
                    "accuracy": accuracy,
                    "float_accuracy": eval_metrics.get("float_accuracy_percent"),
                    "q4_12_accuracy": eval_metrics.get("q4_12_accuracy_percent"),
                    "int8_accuracy": eval_metrics.get("int8_accuracy_percent"),
                    "latency": latency,
                    "cycles_per_result": cbr,
                    "result": metrics.get("simulation_result", ""),
                })
    return records


def format_cycles(value):
    return str(int(round(value))) if abs(value - round(value)) < 1e-6 else f"{value:.1f}"


def select_records(records, include_all=False, min_acc=None, sort_by="latency"):
    baseline_latency = next(
        (r["latency"] for r in records if r["mask"] == "keep_all" and r["build"] == "16-bit" and r["result"] == "PASS"),
        4311,
    )
    filtered = []
    skipped_partial = []
    for record in records:
        if not include_all and record["result"] != "PASS":
            continue
        if not include_all and (record["eval_samples"] or 0) < 10000:
            skipped_partial.append(record)
            continue
        if min_acc is not None and record["accuracy"] < min_acc:
            continue
        entry = dict(record)
        entry["speedup"] = baseline_latency / entry["latency"]
        filtered.append(entry)

    if not include_all:
        deduped = {}
        for entry in filtered:
            key = (
                entry["design"], entry["mask"], entry["build"],
                entry["weights"], entry["fine_tuned"], entry["checkpoint"],
            )
            deduped[key] = entry  # keep latest run for the same configuration
        filtered = list(deduped.values())

    if sort_by == "latency":
        filtered.sort(key=lambda r: (-r["latency"], -r["accuracy"], r["started_at"], r["run_id"]))
    elif sort_by == "accuracy":
        filtered.sort(key=lambda r: (-r["accuracy"], r["latency"], r["started_at"], r["run_id"]))
    else:
        filtered.sort(key=lambda r: (r["started_at"], r["run_id"], -r["latency"]))
    return filtered, skipped_partial


def render_markdown_table(rows, bold_best=True):
    best_latency = min((r["latency"] for r in rows if r["result"] == "PASS"), default=None)
    lines = [
        "| Design | Accuracy | Latency | Speed-up | Cycles / result |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        design = row["design"]
        if row.get("eval_samples") and row["eval_samples"] < 10000:
            design = f"{design} [{row['eval_samples']} imgs]"
        acc = f"{row['accuracy']:.2f}%"
        lat = str(row["latency"])
        spd = f"{row['speedup']:.2f}×"
        cbr = format_cycles(row["cycles_per_result"])
        if bold_best and len(rows) > 1 and row["latency"] == best_latency:
            design, acc, lat, spd, cbr = (f"**{x}**" for x in (design, acc, lat, spd, cbr))
        lines.append(f"| {design} | {acc} | {lat} | {spd} | {cbr} |")
    return "\n".join(lines) + "\n"


def write_leaderboard(output_dir, include_all=False, min_acc=None, sort_by="latency"):
    output_dir = Path(output_dir).expanduser().resolve()
    records = collect_records(output_dir)
    rows, skipped_partial = select_records(records, include_all=include_all, min_acc=min_acc, sort_by=sort_by)
    markdown = render_markdown_table(rows)
    md_path = output_dir / "leaderboard.md"
    csv_path = output_dir / "leaderboard.csv"
    md_path.write_text(markdown, encoding="utf-8")
    fieldnames = (
        "design", "accuracy", "latency", "speedup", "cycles_per_result",
        "mask", "kept_heads", "build", "weights", "fine_tuned",
        "eval_samples", "float_accuracy", "q4_12_accuracy", "int8_accuracy",
        "result", "run_id", "checkpoint",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key, "") for key in fieldnames}
            out["accuracy"] = f"{row['accuracy']:.2f}"
            out["speedup"] = f"{row['speedup']:.2f}"
            out["cycles_per_result"] = format_cycles(row["cycles_per_result"])
            writer.writerow(out)
    return rows, skipped_partial, md_path, csv_path


def validate(parser, args):
    if args.experiment in ("list", "table"):
        return
    if not 1 <= args.samples <= 10000:
        parser.error("--samples must be between 1 and 10000")
    if not 1 <= args.eval_samples <= 10000:
        parser.error("--eval-samples must be between 1 and 10000")
    if args.experiment != "pruning":
        try:
            args.mask = project_mask(args.mask)
        except ValueError as error:
            parser.error(str(error))
    if args.experiment == "pruning":
        if args.mask is not None:
            try:
                args.mask = project_mask(args.mask)
            except ValueError as error:
                parser.error(str(error))
        elif not 1 <= args.prune <= 24:
            parser.error("--prune must be between 1 and 24")
        if args.fine_tune and args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if args.batch_size < 1:
            parser.error("--batch-size must be at least 1")
    if args.experiment in ("quantization", "combined") and args.calib_batches < 1:
        parser.error("--calib-batches must be at least 1")


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.experiment == "list":
        print("baseline      export, full-set accuracy, and 16-bit simulation")
        print("pruning       head ranking, selected prune count, and 16-bit measurement")
        print("quantization  PTQ calibration, full-set accuracy, and INT8 simulation")
        print("combined      16-bit and INT8 measurements for one existing mask")
        print("table         aggregate saved runs into a Design/Accuracy/Latency/Speed-up/Cycles table")
        return 0
    if args.experiment == "table":
        records = collect_records(args.output_dir)
        rows, skipped_partial = select_records(
            records, include_all=args.all, min_acc=args.min_acc, sort_by=args.sort
        )
        print(render_markdown_table(rows), end="")
        if skipped_partial and not args.all:
            print(f"\nNote: skipped {len(skipped_partial)} run(s) with <10000 eval samples (pass --all to include).")
        if args.write:
            _, _, md_path, csv_path = write_leaderboard(
                args.output_dir, include_all=args.all, min_acc=args.min_acc, sort_by=args.sort
            )
            print(f"Wrote {md_path} and {csv_path}")
        return 0
    validate(parser, args)
    run = ExperimentRun(args)
    try:
        if args.experiment == "baseline":
            measure_16bit(run, args.mask, args.checkpoint, args.samples, args.eval_samples)
        elif args.experiment == "pruning":
            run_pruning(run, args)
        elif args.experiment == "quantization":
            run.run("Exporting checkpoint weights",
                    python_script("export_float_weights.py", "--checkpoint", args.checkpoint))
            for variant in scale_variants(args.weights):
                measure_int8(run, args, args.mask, variant)
        else:
            measure_16bit(run, args.mask, args.checkpoint, args.samples, args.eval_samples)
            for variant in scale_variants(args.weights):
                measure_int8(run, args, args.mask, variant)
    except KeyboardInterrupt:
        run.finish("interrupted")
        print(f"\nInterrupted. Partial results: {run.folder}", file=sys.stderr)
        return 130
    except (OSError, subprocess.SubprocessError) as error:
        run.finish("failed")
        print(f"\nExperiment failed: {error}\nPartial results: {run.folder}", file=sys.stderr)
        return 1
    run.finish("completed")
    _, _, md_path, csv_path = write_leaderboard(args.output_dir)
    print(f"\nSaved experiment: {run.folder}")
    print(f"Terminal output: {run.console_path}")
    print(f"Metrics: {run.folder / 'summary.csv'}")
    print(f"Leaderboard: {md_path} ({csv_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
