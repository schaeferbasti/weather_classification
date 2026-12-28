"""Job scripts for the cluster: OAR array jobs (default), SLURM as an alternative.

Every stage is a *task list*: a text file with one line of arguments per task for ``python -m src.phase3.run``.
The scheduler only has to run line ``i`` of that file as job ``i``:

* **OAR:**   ``oarsub -S job.oar.sh --array-param-file tasks.txt``  (OAR passes the line as "$@")
* **SLURM:** ``sbatch --array=1-N job.slurm.sh tasks.txt``         (the script reads line $SLURM_ARRAY_TASK_ID)

Machine-specific settings (repository path, environment, queue, resources) come from ``configs/cluster.toml``
(git-ignored; copy ``configs/cluster.example.toml``). Switching to SLURM = ``scheduler = "slurm"`` there.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import tomllib
from pathlib import Path

from src.common.paths import REPO_ROOT

CONFIG = Path(os.environ.get("P3_CLUSTER_CONFIG", REPO_ROOT / "configs" / "cluster.toml"))


def load_config(path: Path = CONFIG) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path} missing: copy configs/cluster.example.toml and fill it in")
    return tomllib.loads(Path(path).read_text())


def _resource(cfg: dict, resource: str) -> dict:
    """Resource section; cpu_small falls back to cpu, ts_gpu to gpu (+ the ts environment), ts to cpu."""
    res = cfg["resources"]
    if resource in res:
        return res[resource]
    if resource == "ts_gpu" and "gpu" in res:
        env = {k: v for k, v in res.get("ts", {}).items() if k in ("python", "setup")}
        return res["gpu"] | env
    return res["cpu"]


def _python(cfg: dict, res: dict) -> str:
    return res.get("python", cfg.get("python", "python"))  # a resource may use its own environment (ts models)


def _setup_lines(cfg: dict, res: dict | None = None) -> list[str]:
    lines = ["set -eo pipefail", f"cd {shlex.quote(cfg['repo'])}"]
    lines += (res or {}).get("setup", cfg.get("setup", []))  # e.g. "module load cuda", "source .../activate p3"
    lines += ["export PYTHONPATH=\"$PWD${PYTHONPATH:+:$PYTHONPATH}\"",
              "export OMP_NUM_THREADS=\"$P3_NUM_CPUS\" MKL_NUM_THREADS=\"$P3_NUM_CPUS\""]
    return lines


def oar_script(cfg: dict, resource: str, job_name: str, log_dir: Path) -> str:
    res = _resource(cfg, resource)
    lines = ["#!/bin/bash", f"#OAR -n {job_name}", f"#OAR -l {res['oar']},walltime={res['walltime']}",
             f"#OAR -O {log_dir}/{job_name}.%jobid%.out", f"#OAR -E {log_dir}/{job_name}.%jobid%.err"]  # OAR here does not expand %jobname%
    if cfg.get("queue"):
        lines.append(f"#OAR -q {cfg['queue']}")
    if res.get("property"):
        lines.append(f"#OAR -p {res['property']}")
    if cfg.get("besteffort"):
        lines.append("#OAR -t besteffort")
        lines.append("#OAR -t idempotent")  # besteffort jobs that are killed are resubmitted
    lines += ['export P3_NUM_CPUS=$(wc -l < "$OAR_NODEFILE")']  # one line per reserved core
    lines += _setup_lines(cfg, res)
    lines.append(f'{_python(cfg, res)} -m src.phase3.run "$@"')
    return "\n".join(lines) + "\n"


def slurm_script(cfg: dict, resource: str, job_name: str, log_dir: Path) -> str:
    res = _resource(cfg, resource)
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name}", f"#SBATCH --time={res['walltime']}",
             f"#SBATCH --cpus-per-task={res.get('cpus', 4)}", f"#SBATCH --output={log_dir}/%x.%A_%a.out",
             f"#SBATCH --error={log_dir}/%x.%A_%a.err"]
    if res.get("gpus"):
        lines.append(f"#SBATCH --gres=gpu:{res['gpus']}")
    if res.get("mem"):
        lines.append(f"#SBATCH --mem={res['mem']}")
    if cfg.get("queue"):
        lines.append(f"#SBATCH --partition={cfg['queue']}")
    lines += ['TASKS="$1"', 'ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")',
              'export P3_NUM_CPUS="${SLURM_CPUS_PER_TASK:-1}"']
    lines += _setup_lines(cfg, res)
    lines.append(f'eval "{_python(cfg, res)} -m src.phase3.run $ARGS"')
    return "\n".join(lines) + "\n"


def submit(task_file: Path, resource: str, job_name: str, run_dir: Path, dry_run: bool = False) -> list[str]:
    """Write the job script for ``task_file`` and submit it as one array job (one subjob per line)."""
    cfg = load_config()
    task_file = Path(task_file).resolve()
    n = sum(1 for line in task_file.read_text().splitlines() if line.strip())
    if n == 0:
        print(f"{task_file}: no tasks")
        return []
    log_dir = Path(run_dir).resolve() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    scheduler = cfg.get("scheduler", "oar")
    if scheduler == "oar":
        script = task_file.with_suffix(".oar.sh")
        script.write_text(oar_script(cfg, resource, job_name, log_dir))
        command = ["oarsub", "-S", str(script), "--array-param-file", str(task_file)]
    elif scheduler == "slurm":
        script = task_file.with_suffix(".slurm.sh")
        script.write_text(slurm_script(cfg, resource, job_name, log_dir))
        command = ["sbatch", f"--array=1-{n}", str(script), str(task_file)]
    else:
        raise SystemExit(f"unknown scheduler {scheduler!r}")
    script.chmod(0o755)
    print(f"{n} tasks, {script.name}:", " ".join(shlex.quote(c) for c in command))
    if not dry_run:
        subprocess.run(command, check=True)
    return command
