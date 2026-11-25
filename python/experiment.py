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
    re.compile(r"^\s*(float|Q4\.12|INT8) accuracy\s*:\s*([\d.]+)%"),
    re.compile(r"^\s*latency_single_image\s*=\s*(\d+)\s*cycles"),
    re.compile(r"^\s*cycles_between_results\s*=\s*([\d.]+)\s*cycles"),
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

    baseline = commands.add_parser("baseline", help="run the 16-bit baseline")
    add_common_options(baseline)

    pruning = commands.add_parser("pruning", help="rank heads and measure the generated prune<N> mask")
    add_common_options(pruning, include_mask=False)
    pruning.add_argument("--prune", type=int, default=4, help="number of heads to remove (1-24)")
    pruning.add_argument("--overwrite-mask", action="store_true",
                         help="allow replacing an existing head_masks/prune<N>.txt")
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


class ExperimentRun:
    def __init__(self, args):
        started = datetime.now(timezone.utc)
        timestamp = started.strftime("%Y%m%dT%H%M%S.%fZ")
        self.folder = args.output_dir.expanduser().resolve() / f"{timestamp}_{args.experiment}"
        self.artifacts = self.folder / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=False)
        self.console_path = self.folder / "console.log"
        self.manifest_path = self.folder / "run.json"
        self.steps = []
        self.manifest = {
            "run_id": self.folder.name,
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
    run.run(f"Exporting INT8 data ({variant})",
            python_script("export_rtl_data.py", "--samples", args.samples, "--cases", mask, "--int8", scales))
    run.run(f"Evaluating INT8 accuracy ({variant})",
            python_script("eval_fixed.py", "--case", mask, "--samples", args.eval_samples, "--int8", scales))
    run.run(f"Simulating INT8 hardware ({variant})", ["bash", ROOT / "run_sim.sh", "--int8", mask])


def run_pruning(run, args):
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


def validate(parser, args):
    if args.experiment == "list":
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
        if not 1 <= args.prune <= 24:
            parser.error("--prune must be between 1 and 24")
        target = ROOT / "head_masks" / f"prune{args.prune}.txt"
        if target.exists() and not args.overwrite_mask:
            parser.error(f"{target.relative_to(ROOT)} exists; pass --overwrite-mask to replace it")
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
    print(f"\nSaved experiment: {run.folder}")
    print(f"Terminal output: {run.console_path}")
    print(f"Metrics: {run.folder / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
