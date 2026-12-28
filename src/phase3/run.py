"""Phase 3 entry point (Planning.md Section 1.4). Runs on the cluster only; see ``cluster.py``.

Workflow for one run ``<run>`` (all outputs in ``results/phase3/<run>/``)::

    python -m src.phase3.run tasks   --run <run>          # writes tasks/selection.txt, score_cpu.txt, score_gpu.txt
    python -m src.phase3.run submit  --run <run> --stage selection
    #   ... wait until the selection jobs are done (status shows what is missing) ...
    python -m src.phase3.run submit  --run <run> --stage score   # CPU and GPU (Kumo-Tabular) array jobs
    python -m src.phase3.run status  --run <run>
    python -m src.phase3.run collect --run <run>

Time-series models (MiniRocket, KNN-DTW, MOMENT, Mantis; ``ts_models.py``) run in their own run folder and
environment (resources ``ts`` / ``ts_gpu`` in ``configs/cluster.toml``), with the recipe ``p2_all`` only::

    python -m src.phase3.run tasks   --run <tsrun> --classifiers minirocket knn_dtw moment mantis --recipes p2_all
    python -m src.phase3.run submit  --run <tsrun> --stage embed     # MOMENT / Mantis embeddings (GPU), first
    python -m src.phase3.run submit  --run <tsrun> --stage score     # all ts models (CPU), after the embeddings
    python -m src.phase3.run collect --run <tsrun> --with-run 20261210_p3   # + the tabular p2_all scores

The baselines ``p1_all``/``p2_all`` and the tuning recipe need no selection, so ``submit --stage score`` may start
before the selection is done; their tasks are written to ``score_*_noselection.txt`` for that purpose. Every task
skips configurations whose output file already exists, so resubmitting a task list only runs what is missing.

The cluster jobs call the subcommands ``selection`` and ``score`` with one task line each. The number of cores
comes from the scheduler (``P3_NUM_CPUS``).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from src.common.paths import data_dir, results_dir
from src.phase3.embed import EMBED_MODELS
from src.phase3.models import ALL_MODELS, MODEL_NAMES, TS_MODELS
from src.phase3.settings import (BLOCKS, EVENTS, N_RESAMPLES, RANKERS, RECIPES, SFS_SETS, TS_RECIPES, TUNING_RECIPE,
                                 recipe_features)

DATASET = data_dir(2) / "cerra_dataset" / "dataset.parquet"
GPU_CLASSIFIERS = {"kumo"}  # TabArena's Kumo-Tabular needs a GPU
SMALL_CLASSIFIERS = {"linear", "knn", "svm"}  # cheap models: resource "cpu_small" (2 cores on calculco)
RESOURCES = ("cpu", "cpu_small", "gpu", "ts")  # ts = time-series models (own environment, CPU)
CHUNK = {TUNING_RECIPE: 3}  # configurations per task (default: all configurations of a recipe in one task)


def load_dataset(path: Path = DATASET) -> pd.DataFrame:
    """The Phase-2 dataset, sorted in time; positions in this frame are the ``row`` ids of all outputs."""
    df = pd.read_parquet(path).sort_values("valid_time").reset_index(drop=True)
    assert set(df["block"].unique()) == set(BLOCKS)
    return df


def run_dir(run: str, out_root: Path | None = None) -> Path:
    return Path(out_root or results_dir(3)) / run


# ---------------------------------------------------------------------------------------------------------
# Task lists
# ---------------------------------------------------------------------------------------------------------
def selection_tasks(run: str, events, out_root) -> list[str]:
    lines = []
    for event in events:
        for outer in BLOCKS:
            for set_name in SFS_SETS:
                lines.append(f"selection --run {run} --event {event} --outer {outer} --method sfs --set {set_name}")
            for method in RANKERS:
                lines.append(f"selection --run {run} --event {event} --outer {outer} --method {method} --set pool")
    return [line + (f" --out-root {out_root}" if out_root else "") for line in lines]


def score_tasks(run: str, events, classifiers, recipes, out_root) -> dict[str, list[str]]:
    """Task lines by resource ("cpu"/"cpu_small"/"gpu") and whether they need the selection stage."""
    from src.phase3.scoring import configurations

    out = {}
    for event in events:
        for classifier in classifiers:
            resource = ("ts" if classifier in TS_MODELS else "gpu" if classifier in GPU_CLASSIFIERS else
                        "cpu_small" if classifier in SMALL_CLASSIFIERS else "cpu")
            for recipe in recipes:
                if classifier in TS_MODELS and recipe not in TS_RECIPES:
                    continue  # time-series models: windows of the P2 set, no selection, no tuning
                if recipe == TUNING_RECIPE and classifier == "kumo":
                    continue  # no search space: P3-Tuning of Kumo-Tabular = p1_all
                n_configs = len(configurations(recipe, classifier))
                chunk = CHUNK.get(recipe, n_configs)
                needs_selection = recipe_features(recipe)[1] != "all"
                for outer in BLOCKS:
                    for start in range(0, n_configs, chunk):
                        line = (f"score --run {run} --event {event} --classifier {classifier} --outer {outer} "
                                f"--recipe {recipe} --configs {start}:{min(start + chunk, n_configs)}")
                        line += f" --out-root {out_root}" if out_root else ""
                        out.setdefault((resource, needs_selection), []).append(line)
    return out


def write_tasks(args) -> None:
    target = run_dir(args.run, args.out_root) / "tasks"
    target.mkdir(parents=True, exist_ok=True)
    needs_selection = any(recipe_features(recipe)[1] != "all" for recipe in args.recipes)
    files = {"selection.txt": selection_tasks(args.run, args.events, args.out_root) if needs_selection else []}
    files["embed.txt"] = [f"embed --run {args.run} --model {model} --event {event}"
                          + (f" --out-root {args.out_root}" if args.out_root else "")
                          for model in EMBED_MODELS if model in args.classifiers for event in args.events]
    score = score_tasks(args.run, args.events, args.classifiers, args.recipes, args.out_root)
    for resource in RESOURCES:
        files[f"score_{resource}.txt"] = score.get((resource, False), []) + score.get((resource, True), [])
        files[f"score_{resource}_noselection.txt"] = score.get((resource, False), [])
    for name, lines in files.items():
        (target / name).write_text("".join(line + "\n" for line in lines))
        print(f"{target / name}: {len(lines)} tasks")


# ---------------------------------------------------------------------------------------------------------
# Status: which outputs are missing
# ---------------------------------------------------------------------------------------------------------
def status(args) -> None:
    from src.phase3.scoring import configurations, score_path
    from src.phase3.selection import selection_path

    out = run_dir(args.run, args.out_root)
    tasks = out / "tasks"
    missing_sel = [line for line in (tasks / "selection.txt").read_text().splitlines()
                   if not selection_path(out, *_selection_key(line)).exists()]
    print(f"selection: {len(missing_sel)} of {len((tasks / 'selection.txt').read_text().splitlines())} tasks missing")
    from src.phase3.embed import embedding_path

    embed_lines = (tasks / "embed.txt").read_text().splitlines() if (tasks / "embed.txt").exists() else []
    missing_embed = [line for line in embed_lines
                     if not embedding_path(out, _parse_task(line).model, _parse_task(line).event).exists()]
    if embed_lines:
        print(f"embed: {len(missing_embed)} of {len(embed_lines)} tasks missing")
    for resource in RESOURCES:
        if not (tasks / f"score_{resource}.txt").exists():
            continue
        lines = (tasks / f"score_{resource}.txt").read_text().splitlines()
        missing = []
        for line in lines:
            a = _parse_task(line)
            start, stop = (int(v) for v in a.configs.split(":"))
            configs = configurations(a.recipe, a.classifier)[start:stop]
            if not all(score_path(out, a.event, a.classifier, a.recipe, a.outer, c["id"]).exists() for c in configs):
                missing.append(line)
        print(f"score ({resource}): {len(missing)} of {len(lines)} tasks missing")
        if args.write_missing:
            (tasks / f"missing_score_{resource}.txt").write_text("".join(m + "\n" for m in missing))
    if args.write_missing:
        (tasks / "missing_selection.txt").write_text("".join(m + "\n" for m in missing_sel))
        (tasks / "missing_embed.txt").write_text("".join(m + "\n" for m in missing_embed))
        print(f"missing tasks written to {tasks}/missing_*.txt (resubmit with submit --task-file)")


def _parse_task(line: str):
    return build_parser().parse_args(line.split())


def _selection_key(line: str):
    a = _parse_task(line)
    return a.event, a.outer, a.method, a.set


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--run", required=True, help="run name, e.g. 20261211_p3")
        p.add_argument("--out-root", type=Path, default=None, help="default: results/phase3")
        return p

    p = common(sub.add_parser("tasks", help="write the task lists"))
    p.add_argument("--events", nargs="+", default=list(EVENTS), choices=EVENTS)
    p.add_argument("--classifiers", nargs="+", default=list(MODEL_NAMES), choices=ALL_MODELS)
    p.add_argument("--recipes", nargs="+", default=list(RECIPES), choices=RECIPES)

    p = common(sub.add_parser("submit", help="submit a task list as an array job"))
    p.add_argument("--stage", choices=["selection", "embed", "score", "score-noselection"])
    p.add_argument("--task-file", type=Path, help="submit this task list instead (e.g. missing_score_cpu.txt)")
    p.add_argument("--resource", choices=[*RESOURCES, "ts_gpu"], default="cpu", help="with --task-file")
    p.add_argument("--dry-run", action="store_true", help="write the job script, print the command, do not submit")

    p = common(sub.add_parser("status", help="count missing outputs"))
    p.add_argument("--write-missing", action="store_true", help="write task lists of the missing tasks")

    p = common(sub.add_parser("collect", help="choices, scores and bootstrap from all outputs"))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--with-run", nargs="*", default=[],
                   help="also use these runs' score files of the recipes present in this run (e.g. 20261210_p3)")

    p = common(sub.add_parser("embed", help="one embedding task: MOMENT / Mantis, one event (GPU cluster job)"))
    p.add_argument("--model", required=True, choices=EMBED_MODELS)
    p.add_argument("--event", required=True, choices=EVENTS)
    p.add_argument("--overwrite", action="store_true")

    p = common(sub.add_parser("selection", help="one selection task (cluster job)"))
    p.add_argument("--event", required=True, choices=EVENTS)
    p.add_argument("--outer", required=True, type=int, choices=BLOCKS)
    p.add_argument("--method", required=True, choices=["sfs", *RANKERS])
    p.add_argument("--set", required=True, choices=["p1", "p2", "pool"])
    p.add_argument("--overwrite", action="store_true")

    p = common(sub.add_parser("score", help="one scoring task (cluster job)"))
    p.add_argument("--event", required=True, choices=EVENTS)
    p.add_argument("--classifier", required=True, choices=ALL_MODELS)
    p.add_argument("--outer", required=True, type=int, choices=BLOCKS)
    p.add_argument("--recipe", required=True, choices=RECIPES)
    p.add_argument("--configs", default="0:", help="slice of the configuration list, e.g. 0:3")
    p.add_argument("--n-resamples", type=int, default=N_RESAMPLES)
    p.add_argument("--overwrite", action="store_true")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    num_cpus = int(os.environ.get("P3_NUM_CPUS", "1"))
    out = run_dir(args.run, args.out_root)
    if args.command == "tasks":
        write_tasks(args)
    elif args.command == "submit":
        from src.phase3.cluster import submit

        tasks = out / "tasks"
        if args.task_file:
            submit(args.task_file, args.resource, f"p3_{args.run}", out, args.dry_run)
        elif args.stage == "selection":
            submit(tasks / "selection.txt", "cpu", f"p3sel_{args.run}", out, args.dry_run)
        elif args.stage == "embed":
            submit(tasks / "embed.txt", "ts_gpu", f"p3emb_{args.run}", out, args.dry_run)
        else:
            suffix = "_noselection" if args.stage == "score-noselection" else ""
            for resource in RESOURCES:
                if (tasks / f"score_{resource}{suffix}.txt").exists():  # older runs have no score_ts.txt
                    submit(tasks / f"score_{resource}{suffix}.txt", resource, f"p3{resource}_{args.run}", out,
                           args.dry_run)
    elif args.command == "status":
        status(args)
    elif args.command == "collect":
        from src.phase3.collect import run_collect

        run_collect(load_dataset(), out, n_boot=args.n_boot,
                    extra_runs=[run_dir(r, args.out_root) for r in args.with_run])
    elif args.command == "embed":
        from src.phase3.embed import run_embedding

        run_embedding(load_dataset(), args.model, args.event, out, overwrite=args.overwrite)
    elif args.command == "selection":
        from src.phase3.selection import run_selection

        run_selection(load_dataset(), args.event, args.outer, args.method, args.set, out, num_cpus=num_cpus,
                      overwrite=args.overwrite)
    elif args.command == "score":
        from src.phase3.scoring import run_scoring

        start, _, stop = args.configs.partition(":")
        num_gpus = 1 if args.classifier in GPU_CLASSIFIERS else 0
        run_scoring(load_dataset(), args.event, args.classifier, args.outer, args.recipe, out,
                    config_slice=slice(int(start or 0), int(stop) if stop else None), n_resamples=args.n_resamples,
                    num_cpus=num_cpus, num_gpus=num_gpus, overwrite=args.overwrite)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
