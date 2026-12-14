"""Run heavy jobs on Kaggle from the Mac terminal.

    uv run python scripts/kaggle_ops.py push-code       # upload committed code (private dataset)
    uv run python scripts/kaggle_ops.py push cache      # CPU job: manifests + 256-px cache
    uv run python scripts/kaggle_ops.py push params --reference nih      # CPU job: AINH tables
    uv run python scripts/kaggle_ops.py push predict --name preds --from-runs baseline ainh
    uv run python scripts/kaggle_ops.py push train --name baseline --config configs/queue_baseline.yaml
    uv run python scripts/kaggle_ops.py status cache    # running / complete / error
    uv run python scripts/kaggle_ops.py fetch baseline  # download outputs, merge runs.csv

The code is shipped as a private Kaggle dataset `<user>/medharm-code` built from `git archive HEAD`
plus a COMMIT file, so every Kaggle result is tied to a commit. Uncommitted changes are refused.
Kernels are private. Overrides after `--set` are passed to the job's config (key=value).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

from medharm.utils.runlog import append_row

ROOT = Path(__file__).resolve().parent.parent
STAGING = ROOT / "data" / "kaggle_staging"
CODE_SLUG = "medharm-code"
RAW_DATASETS = ["nih-chest-xrays/data", "ashery/chexpert"]


def user() -> str:
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]


def kaggle(*args: str, check: bool = True) -> str:
    res = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and res.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res.stdout + res.stderr


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# ----------------------------------------------------------------------------------------------- code


def push_code(_: argparse.Namespace) -> None:
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("Commit your changes first: Kaggle must run exactly a committed version.")
    commit = git("rev-parse", "--short", "HEAD")
    d = STAGING / "code"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    archive = d / "medharm_code.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), "HEAD"], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("COMMIT", commit + "\n")
    meta = {"title": CODE_SLUG, "id": f"{user()}/{CODE_SLUG}", "licenses": [{"name": "other"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))

    exists = "ready" in kaggle("datasets", "status", meta["id"], check=False)
    if exists:
        kaggle("datasets", "version", "-p", str(d), "-m", f"commit {commit}")
    else:
        kaggle("datasets", "create", "-p", str(d))  # private by default
    # The status of an existing dataset stays "ready" until the new version starts processing,
    # so polling it straight away returns the *previous* version's state and a kernel pushed
    # next would mount stale code. Wait for the transition out of ready before waiting for it
    # to come back; kernels also check the commit themselves (expect_commit).
    for _ in range(12):
        if exists and "ready" not in kaggle("datasets", "status", meta["id"], check=False):
            break
        time.sleep(5)
    for _ in range(60):
        if "ready" in kaggle("datasets", "status", meta["id"], check=False):
            print(f"code {commit} -> {meta['id']} (private)")
            return
        time.sleep(5)
    sys.exit("dataset did not become ready in 5 min; check kaggle.com")


# ------------------------------------------------------------------------------------------------ jobs


def job_cache(args: argparse.Namespace) -> dict:
    return {
        "slug": "medharm-cache",
        "gpu": False,
        "datasets": RAW_DATASETS,
        "kernels": [],
        "job": {
            "needs_raw": True,
            "commands": [
                ["scripts/build_manifests.py", "--config", "configs/base.yaml", "paths.raw_root={raw}"],
                [
                    "scripts/build_cache.py",
                    "--config",
                    "configs/base.yaml",
                    "paths.raw_root={raw}",
                    "paths.cache_root={out}/cache",
                    "cache.workers=4",
                    *args.set,
                ],
            ],
        },
    }


# One table per (variant, reference): what `--set` turns the method into. `smooth_only` is built
# for the CheXpert reference only — experiment 4.1 measured it as a near-duplicate of the main
# variant when NIH is the reference.
PARAM_VARIANTS = {
    "main": [],
    "tau095": ["tau=0.95"],
    "tau098": ["tau=0.98"],
    "bright_only": ["noise=off"],
    "noise_only": ["brightness=false"],
    "global": ["mode=global"],
    "cluster": ["mode=cluster"],
    "smooth_only": ["noise=smooth_only"],
}
SMOOTH_ONLY_REFERENCE = "chexpert"
# Variants that differ in how the reference is fitted rather than in the method's arguments:
# extra build_norm_params.py flags. Not part of the default set — they are built on request
# (`--variants nofind`) into a kernel of their own, see job_params.
PARAM_EXTRA_VARIANTS = {
    "nofind": ["--fit-subset", "no_finding"],
    # AINH-main also on the other source's train and val images, for the methods that see them
    # (site unlearning, CUT) and for choosing the final architecture on its val split
    "full": ["--other-splits", "train", "val", "test", "test_expert"],
}
# Tables that are the same method as an existing one over more images keep that method's name, so
# configs and run keys do not change; their kernel must then be the only params kernel a job mounts.
PARAM_TABLE_NAME = {"full": "main"}


def job_params(args: argparse.Namespace) -> dict:
    """CPU job: search (alpha, noise_s) once for every image a run with this reference touches.

    One kernel per reference, so the two directions build concurrently and a failure costs one
    direction rather than all 15 tables. `--variants` builds only the named tables, into a kernel
    named after them (`medharm-params-<ref>-<variants>`): a kernel's output is replaced by its
    latest version, so rebuilding `medharm-params-<ref>` with fewer tables would take the others
    away from every job that mounts it.
    """
    ref = args.reference
    wanted = args.variants or [
        v for v in PARAM_VARIANTS if v != "smooth_only" or ref == SMOOTH_ONLY_REFERENCE
    ]
    unknown = set(wanted) - set(PARAM_VARIANTS) - set(PARAM_EXTRA_VARIANTS)
    if unknown:
        sys.exit(f"unknown param variants: {sorted(unknown)}")
    commands = []
    for variant in wanted:
        overrides = PARAM_VARIANTS.get(variant, [])
        extra = PARAM_EXTRA_VARIANTS.get(variant, [])
        name = PARAM_TABLE_NAME.get(variant, variant)
        commands.append(
            [
                "scripts/build_norm_params.py",
                "--reference",
                ref,
                # first: a multi-value flag such as --other-splits would swallow the positional
                # config overrides at the end of the command
                *extra,
                "--variant",
                name,
                "--out",
                f"{{out}}/norm_params/{name}_{ref}.npz",
                "--workers",
                "4",
                *[arg for override in overrides for arg in ("--set", override)],
                "paths.cache_root={cache}",
                *args.set,
            ]
        )
    suffix = "-" + "-".join(args.variants) if args.variants else ""
    return {
        "slug": f"medharm-params-{ref}{suffix}",
        "gpu": False,
        "datasets": [],
        "kernels": [f"{user()}/medharm-cache"],
        "job": {"needs_cache": True, "commands": commands},
    }


def job_train(args: argparse.Namespace) -> dict:
    # AINH runs read parameter tables; the template links them into the repo as data/norm_params,
    # which is where configs/queue_ainh.yaml expects them.
    param_kernels = [f"{user()}/medharm-params-{r}" for r in args.params] if args.params else []
    return {
        "slug": f"medharm-{args.name}",
        "gpu": not args.cpu,
        "datasets": [],
        "kernels": [f"{user()}/medharm-cache", *param_kernels],
        "job": {
            "needs_cache": True,
            "needs_params": bool(param_kernels),
            "commands": [
                [
                    "scripts/run_queue.py",
                    "--config",
                    args.config,
                    "paths.cache_root={cache}",
                    "experiment.output_dir={out}/results",
                    "train.num_workers=4",
                    *args.set,
                ],
            ],
        },
    }


def job_predict(args: argparse.Namespace) -> dict:
    """GPU job: recover per-image predictions from every finished run, for the bootstrap.

    Mounts the kernels that hold the checkpoints and scores their test splits again (~1.5 min
    per run) instead of retraining (~24 h). `--runs {input}` lets the script find every
    `*/best.pt` under the mounted inputs, so adding a kernel needs no change here.
    """
    run_kernels = [f"{user()}/medharm-{n}" for n in args.from_runs]
    # AINH runs rebuild their normalizer from a parameter table, so the params kernels have to
    # be mounted here too — not only in the train job.
    param_kernels = [f"{user()}/medharm-params-{r}" for r in args.params or ("nih", "chexpert")]
    return {
        "slug": f"medharm-{args.name}",
        "gpu": not args.cpu,
        "datasets": [],
        "kernels": [f"{user()}/medharm-cache", *param_kernels, *run_kernels],
        "job": {
            "needs_cache": True,
            "needs_params": True,
            "commands": [
                [
                    "scripts/predict_runs.py",
                    "--runs",
                    "{input}",
                    "--out",
                    "{out}/predictions",
                    "--cache-root",
                    "{cache}",
                    *args.extra.split(),
                    *args.set,
                ],
            ],
        },
    }


# CUT before a classifier that was trained on the same normalization: (normalizer args for
# train_cut.py, params kernels, kernels holding the classifiers, which of their runs to score)
CUT_PRE = {
    "raw": (
        [],
        [],
        ["baseline", "baseline-s43", "baseline-s44"],
        r"^baseline_nih2chexpert_raw_resnet18_s\d+$",
    ),
    "ainh": (
        [
            "--norm",
            "ainh_table",
            "--norm-param",
            "table=data/norm_params/main_nih.npz",
            "--norm-param",
            "variant=main",
        ],
        ["nih-full"],  # the only params kernel: its main_nih.npz also covers CheXpert train and val
        ["ainh"],
        r"^ainh_nih2chexpert_ainh_table-main_resnet18_s\d+$",
    ),
}


def job_cut(args: argparse.Namespace) -> dict:
    """GPU job: train CUT (CheXpert -> NIH style), translate CheXpert val/test, score classifiers.

    `--cut-pre raw` is CUT alone, scored by the raw NIH classifiers; `--cut-pre ainh` is the
    hybrid: AINH first, CUT on what is left, scored by the AINH classifiers. The translated cache
    lives in scratch; the generator, a preview and the per-image predictions are the output.
    """
    norm_args, params, run_names, match = CUT_PRE[args.cut_pre]
    kernels = [f"{user()}/medharm-cache"]
    kernels += [f"{user()}/medharm-params-{p}" for p in params]
    kernels += [f"{user()}/medharm-{n}" for n in run_names]
    cut_out, cache_cut = "{out}/cut", "{work}/cache_cut/chexpert"
    return {
        "slug": f"medharm-{args.name}",
        "gpu": not args.cpu,
        "datasets": [],
        "kernels": kernels,
        "job": {
            "needs_cache": True,
            "needs_params": bool(params),
            "commands": [
                [
                    "scripts/train_cut.py",
                    "--from",
                    "chexpert",
                    "--to",
                    "nih",
                    "--out",
                    cut_out,
                    "--iters",
                    str(args.iters),
                    *norm_args,
                    *args.extra.split(),
                    "paths.cache_root={cache}",
                ],
                [
                    "scripts/translate_cut.py",
                    "--cut",
                    cut_out,
                    "--out",
                    cache_cut,
                    "--preview",
                    f"{cut_out}/preview.png",
                    "paths.cache_root={cache}",
                ],
                [
                    "scripts/predict_runs.py",
                    "--runs",
                    "{input}",
                    "--match",
                    match,
                    "--sources",
                    "chexpert",
                    "--splits",
                    "val",
                    "test",
                    "test_expert",
                    "--cache-override",
                    f"chexpert={cache_cut}",
                    "--identity-norm",
                    "--out",
                    "{out}/predictions",
                    "--cache-root",
                    "{cache}",
                ],
            ],
        },
    }


JOBS = {"cache": job_cache, "params": job_params, "train": job_train, "predict": job_predict, "cut": job_cut}


def push(args: argparse.Namespace) -> None:
    spec = JOBS[args.job](args)
    # A local simulation exercises a job's commands but not its kernel sources, which is how a
    # predict job once declared needs_params without mounting a params kernel and died on the
    # spot after the queue wait. Cheap to check here, where the mistake is made.
    for need, marker in (("needs_cache", "medharm-cache"), ("needs_params", "medharm-params-")):
        if spec["job"].get(need) and not any(marker in k for k in spec["kernels"]):
            sys.exit(f"{spec['slug']}: job sets {need} but no {marker}* kernel is attached")
    d = STAGING / spec["slug"]
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    template = (ROOT / "kaggle" / "kernel_template.py").read_text()
    job = spec["job"] | {"expect_commit": git("rev-parse", "--short", "HEAD")}
    (d / "run.py").write_text(template.replace("__JOB_JSON__", json.dumps(job)))
    meta = {
        "id": f"{user()}/{spec['slug']}",
        "title": spec["slug"],
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [*spec["datasets"], f"{user()}/{CODE_SLUG}"],
        "competition_sources": [],
        "kernel_sources": spec["kernels"],
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(kaggle("kernels", "push", "-p", str(d)).strip())
    print(f"status: uv run python scripts/kaggle_ops.py status {spec['slug'].removeprefix('medharm-')}")


def slug(name: str) -> str:
    return f"{user()}/medharm-{name}"


def status(args: argparse.Namespace) -> None:
    print(kaggle("kernels", "status", slug(args.name)).strip())


def fetch(args: argparse.Namespace) -> None:
    out = ROOT / "results" / "kaggle" / args.name
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", slug(args.name), "-p", str(out), "--force")
    print(f"downloaded -> {out}")
    runs = out / "results" / "runs.csv"
    if runs.exists():
        merge_runs(runs, ROOT / "results" / "runs.csv")


def merge_runs(src: Path, dst: Path) -> None:
    """Append Kaggle rows to the local runs.csv, skipping run_ids already present."""
    new = pd.read_csv(src, dtype=str, keep_default_na=False)
    seen = set(pd.read_csv(dst, dtype=str, keep_default_na=False)["run_id"]) if dst.exists() else set()
    added = 0
    for row in new.to_dict("records"):
        if row["run_id"] not in seen:
            append_row(dst, row | {"host": f"kaggle:{row.get('host', '')}"})
            added += 1
    print(f"runs.csv: +{added} rows ({len(new) - added} already present)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("push-code").set_defaults(func=push_code)
    p = sub.add_parser("push")
    p.add_argument("job", choices=JOBS)
    p.add_argument("--name", default="train", help="kernel name for train jobs, e.g. baseline")
    p.add_argument("--config", default="configs/queue_baseline.yaml")
    p.add_argument("--reference", default="nih", help="reference source for a params job")
    p.add_argument(
        "--variants", nargs="*", default=[], help="params job: build only these tables (own kernel)"
    )
    p.add_argument(
        "--params", nargs="*", default=[], help="references whose parameter tables a train job needs"
    )
    p.add_argument(
        "--from-runs", nargs="*", default=[], help="kernel names whose checkpoints a predict job scores"
    )
    p.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    p.add_argument(
        "--extra",
        default="",
        help='predict/cut jobs: extra script flags, one string: --extra="--sources chexpert --splits val"',
    )
    p.add_argument("--cut-pre", choices=CUT_PRE, default="raw", help="cut job: normalization before CUT")
    p.add_argument("--iters", type=int, default=60_000, help="cut job: training iterations")
    p.add_argument("--cpu", action="store_true", help="predict job: run on CPU instead of GPU")
    p.set_defaults(func=push)
    for name, fn in (("status", status), ("fetch", fetch)):
        q = sub.add_parser(name)
        q.add_argument("name", help="cache / baseline / ...")
        q.set_defaults(func=fn)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
