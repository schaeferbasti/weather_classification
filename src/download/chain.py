"""Sequential CDS download as a chain of cluster jobs: one request at a time, crop, split, next request.

    python -m src.download.chain plan                # request list (no CDS request; --check-costs asks the costing API)
    python -m src.download.chain status
    python -m src.download.chain submit              # first job of the chain (OAR; SLURM via configs/cluster.toml)
    python -m src.download.chain run                 # the same worker as a plain loop (e.g. in tmux on the frontend)
    python -m src.download.chain stop                # the running job finishes its current step, no successor

**Chain.** Every job first submits its successor with a dependency on itself (OAR ``-a``, SLURM
``--dependency=afterany``), then works through the request list until the list is done, ``stop`` was called, or its
time budget is used up. If the job is killed at its walltime, the successor still starts and continues.

**One request at a time** (CDS policy since Oct 2026). The CDS request id is stored in ``_state/state.json`` *before*
waiting, so a new job reattaches to a request that is already queued instead of submitting it again. A lock file
with a heartbeat makes sure that only one worker is active (a second one exits without doing anything).

**Per request:** submit, wait, download to ``_raw/<name>.part`` (renamed when complete), open (a zip with several
NetCDF files is merged), crop CERRA to ``CROP_BOX`` (ERA5 is cut by the CDS), split into monthly files
(by forecast start month, as in Phases 1-2), delete the raw file. A request that fails is retried 3 times, then
skipped and listed in ``status``.

Output: ``<out>/cerra/<stream>_<an|fc1..>_<YYYYMM>.nc``, ``<out>/era5/<stream>_<YYYYMM>.nc`` and
``<out>/era5/<invariant>.nc``; default ``<out>`` = ``data/phase3/download``.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common.paths import data_dir
from src.download.catalogue import (CERRA_CYCLES, COST_LIMIT, COST_PER_FIELD, END, ERA5_HOURS, ERA5_INVARIANT,
                                    LOCAL_AREA, START, STREAMS, SYNOPTIC_AREA, lead_tag)

DEFAULT_OUT = data_dir(3) / "download"
POLL_SECONDS = 60
HEARTBEAT_STALE = 15 * 60
MAX_ATTEMPTS = 3


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now()}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------
# Plan: the request list
# ---------------------------------------------------------------------------------------------------------
def month_days(start: str, end: str) -> list[tuple[str, list[int]]]:
    days = pd.date_range(start, end, freq="D")
    return [(str(month), [d.day for d in group]) for month, group in days.groupby(days.to_period("M")).items()]


def pack_months(stream, start: str, end: str, max_fields: int | None) -> list[list[tuple[str, list[int]]]]:
    """Months of the same year and the same day list, packed under the cost limit (Cartesian year x month x day)."""
    limit_fields = COST_LIMIT[stream.dataset] // COST_PER_FIELD
    if max_fields:
        limit_fields = min(limit_fields, max_fields)
    groups: dict = {}
    for month, days in month_days(start, end):
        groups.setdefault((month[:4], tuple(days)), []).append((month, days))
    chunks = []
    for (_, days), months in groups.items():
        per_month = stream.fields_per_day() * len(days)
        k = max(1, limit_fields // per_month)
        chunks += [months[i:i + k] for i in range(0, len(months), k)]
    return sorted(chunks, key=lambda c: c[0][0])


def build_request(stream, months, lead) -> dict:
    request = {k: v for k, v in stream.extra.items()}
    request["variable"] = list(stream.variables)
    request["year"] = [months[0][0][:4]]
    request["month"] = [m[5:7] for m, _ in months]
    request["day"] = [f"{d:02d}" for d in months[0][1]]
    request["data_format"] = "netcdf"
    if stream.source == "cerra":
        request["data_type"] = ["reanalysis"]
        request["product_type"] = "analysis" if lead == 0 else "forecast"
        request["time"] = CERRA_CYCLES
        if lead:
            request["leadtime_hour"] = [str(lead)]
    else:
        request["product_type"] = ["reanalysis"]
        request["time"] = ERA5_HOURS
        request["download_format"] = "unarchived"
    return request


def make_plan(start: str = START, end: str = END, streams=None, max_fields: int | None = None) -> list[dict]:
    """ERA5 first (fast, cut by the CDS), then CERRA stream by stream."""
    jobs = []
    for area_name, area in (("local", LOCAL_AREA), ("synoptic", SYNOPTIC_AREA)):
        jobs.append({"name": f"era5_invariant_{area_name}", "source": "era5", "stream": None, "lead": None,
                     "dataset": "reanalysis-era5-single-levels", "request": {**ERA5_INVARIANT, "area": area},
                     "months": [], "fields": 2})
    names = streams or list(STREAMS)
    ordered = [STREAMS[n] for n in names if STREAMS[n].source == "era5"] + \
              [STREAMS[n] for n in names if STREAMS[n].source == "cerra"]
    for stream in ordered:
        for lead in (stream.leads or [None]):
            for months in pack_months(stream, start, end, max_fields):
                tag = lead_tag(lead)
                span = months[0][0].replace("-", "") + ("" if len(months) == 1 else
                                                        "+" + "+".join(m[0][5:7] for m in months[1:]))
                jobs.append({"name": f"{stream.name}{'_' + tag if tag else ''}_{span}", "source": stream.source,
                             "stream": stream.name, "lead": lead, "dataset": stream.dataset,
                             "request": build_request(stream, months, lead), "months": [m for m, _ in months],
                             "fields": stream.fields_per_day() * sum(len(d) for _, d in months)})
    return jobs


def outputs(job: dict, out: Path) -> list[Path]:
    if job["stream"] is None:
        return [out / "era5" / f"{job['name']}.nc"]
    tag = lead_tag(job["lead"])
    folder = out / job["source"]
    return [folder / f"{job['stream']}{'_' + tag if tag else ''}_{m.replace('-', '')}.nc" for m in job["months"]]


def is_done(job: dict, out: Path) -> bool:
    return all(p.exists() for p in outputs(job, out))


# ---------------------------------------------------------------------------------------------------------
# State and lock
# ---------------------------------------------------------------------------------------------------------
class State:
    def __init__(self, out: Path):
        self.dir = out / "_state"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"current": None, "attempts": {},
                                                                                     "failed": {}, "history": []}

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)


def job_alive(owner: str) -> bool | None:
    """Is the scheduler job ``owner`` still queued/running? None if it cannot be checked (not a job id, no tool)."""
    if not owner.isdigit():
        return None
    for command, dead in ((["oarstat", "-s", "-j", owner], ("Terminated", "Error")),
                          (["squeue", "-h", "-j", owner, "-o", "%T"], None)):
        if shutil.which(command[0]) is None:
            continue
        try:
            text = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        if dead is None:  # squeue prints nothing for a finished job
            return bool(text)
        return bool(text) and not any(word in text for word in dead)
    return None


class Lock:
    """Only one worker at a time. The lock of a finished/killed job, of ``after``, or with a stale heartbeat is taken
    over (a successor only starts after its predecessor has ended, so its lock is usually still fresh)."""

    def __init__(self, state_dir: Path, owner: str):
        self.path, self.owner, self._stop = state_dir / "lock.json", owner, threading.Event()

    def acquire(self, after: str | None) -> bool:
        if self.path.exists():
            lock = json.loads(self.path.read_text())
            age = time.time() - lock["heartbeat"]
            alive = job_alive(lock["owner"])
            if lock["owner"] != after and alive is not False and age < HEARTBEAT_STALE:
                log(f"another worker is active ({lock['owner']}, heartbeat {age:.0f} s ago): exit")
                return False
            log(f"taking over the lock of {lock['owner']} (heartbeat {age:.0f} s ago, job alive: {alive})")
        self._beat()
        threading.Thread(target=self._loop, daemon=True).start()
        return True

    def _beat(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"owner": self.owner, "heartbeat": time.time(), "time": now()}))
        tmp.replace(self.path)

    def _loop(self) -> None:
        while not self._stop.wait(60):
            self._beat()

    def release(self) -> None:
        self._stop.set()
        if self.path.exists() and json.loads(self.path.read_text())["owner"] == self.owner:
            self.path.unlink()


# ---------------------------------------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------------------------------------
def open_raw(raw: Path, work: Path):
    import xarray as xr

    if zipfile.is_zipfile(raw):
        target = work / (raw.stem + "_unzipped")
        shutil.rmtree(target, ignore_errors=True)
        with zipfile.ZipFile(raw) as z:
            z.extractall(target)
        parts = [xr.open_dataset(p) for p in sorted(target.glob("*.nc"))]
        return xr.merge(parts, compat="override", join="outer"), target
    return xr.open_dataset(raw), None


def postprocess(job: dict, raw: Path, out: Path) -> None:
    import numpy as np

    from src.common.cerra.download import crop_to_box

    ds, unzipped = open_raw(raw, raw.parent)
    try:
        if job["source"] == "cerra":
            ds = crop_to_box(ds)
        ds = ds.load()
        time_name = "valid_time" if "valid_time" in ds.dims else "time"
        targets = outputs(job, out)
        targets[0].parent.mkdir(parents=True, exist_ok=True)
        if job["stream"] is None:
            pieces = [(targets[0], ds)]
        else:
            start_time = ds[time_name].values - np.timedelta64(job["lead"] or 0, "h")  # forecast start
            month = pd.DatetimeIndex(start_time).to_period("M").astype(str)
            pieces = []
            for m, target in zip(job["months"], targets, strict=True):
                piece = ds.isel({time_name: np.flatnonzero(month == m)})
                if piece.sizes[time_name] == 0:
                    raise ValueError(f"{job['name']}: no data for {m}")
                pieces.append((target, piece))
        for target, piece in pieces:
            tmp = target.with_suffix(".nc.part")
            piece.to_netcdf(tmp)
            tmp.replace(target)  # a half-written file never looks finished
            log(f"  wrote {target.name} ({dict(piece.sizes)})")
    finally:
        ds.close()
        if unzipped is not None:
            shutil.rmtree(unzipped, ignore_errors=True)


# ---------------------------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------------------------
def client():
    import cdsapi

    return cdsapi.Client().client  # ecmwf-datastores client, credentials from ~/.cdsapirc


def process(job: dict, state: State, out: Path, raw_dir: Path, deadline: float, stop_file: Path) -> str:
    """One request: 'done', 'failed' or 'interrupted' (deadline / stop: the request id stays in the state)."""
    c = client()
    current = state.data.get("current")
    if current and current["job"] == job["name"] and current.get("request_id"):
        remote = c.get_remote(current["request_id"])
        log(f"{job['name']}: reattached to request {current['request_id']}")
    else:
        remote = c.submit(job["dataset"], job["request"])
        state.data["current"] = {"job": job["name"], "request_id": remote.request_id, "submitted": now()}
        state.save()
        log(f"{job['name']}: submitted request {remote.request_id} ({job['fields']} fields)")
    while True:
        status = remote.status
        if status == "successful":
            break
        if status in ("failed", "rejected", "dismissed", "deleted"):
            try:
                _ = remote.results_ready  # raises with the CDS error message
            except Exception as err:  # noqa: BLE001 - the message is what matters
                status = f"{status}: {err}"
            log(f"{job['name']}: {status}")
            state.data["current"] = None
            state.data["attempts"][job["name"]] = state.data["attempts"].get(job["name"], 0) + 1
            state.data["failed"][job["name"]] = status[:2000]
            state.save()
            return "failed"
        if time.time() > deadline or stop_file.exists():
            log(f"{job['name']}: still {status}; stopping here, the next worker reattaches")
            return "interrupted"
        time.sleep(POLL_SECONDS)
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_dir / f"{job['name']}.raw"
    if not raw.exists():
        part = raw.with_suffix(".part")
        log(f"{job['name']}: downloading")
        remote.download(str(part))
        part.replace(raw)
        log(f"{job['name']}: downloaded {raw.stat().st_size / 1e9:.2f} GB")
    postprocess(job, raw, out)
    raw.unlink()
    try:
        remote.delete()  # frees the result on the CDS side
    except Exception:  # noqa: BLE001 - not important
        pass
    state.data["current"] = None
    state.data["failed"].pop(job["name"], None)
    state.data["history"].append({"job": job["name"], "finished": now()})
    state.save()
    return "done"


def load_plan(out: Path) -> list[dict]:
    path = out / "_state" / "plan.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python -m src.download.chain plan` first")
    return json.loads(path.read_text())


def remaining(plan: list[dict], out: Path, state: State) -> list[dict]:
    return [j for j in plan if not is_done(j, out) and state.data["attempts"].get(j["name"], 0) < MAX_ATTEMPTS]


def work(out: Path, raw_dir: Path, budget_hours: float | None, after: str | None, chain: bool) -> None:
    owner = os.environ.get("OAR_JOB_ID") or os.environ.get("SLURM_JOB_ID") or f"{socket.gethostname()}:{os.getpid()}"
    state = State(out)
    stop_file = state.dir / "STOP"
    if stop_file.exists():
        log("STOP file present: exit without successor (delete it to continue)")
        return
    plan = load_plan(out)
    if not remaining(plan, out, state):
        log("nothing left to do")
        return
    lock = Lock(state.dir, owner)
    if not lock.acquire(after):
        return
    if chain:
        submit_job(out, raw_dir, after=owner)  # successor first: the chain survives a walltime kill
    deadline = time.time() + (budget_hours * 3600 if budget_hours is not None else float("inf"))
    try:
        while not stop_file.exists():
            state = State(out)
            todo = remaining(plan, out, state)
            if todo and not state.data.get("current") and time.time() > deadline:
                break  # no new request after the budget; an open request is still followed up
            if not todo:
                log("all requests done")
                break
            current = state.data.get("current")  # an open request first
            job = next((j for j in todo if current and j["name"] == current["job"]), todo[0])
            log(f"{len(todo)} requests left; next: {job['name']}")
            if process(job, state, out, raw_dir, deadline, stop_file) == "interrupted" or time.time() > deadline:
                break
    finally:
        lock.release()


# ---------------------------------------------------------------------------------------------------------
# Scheduler (configs/cluster.toml, section [resources.download])
# ---------------------------------------------------------------------------------------------------------
def submit_job(out: Path, raw_dir: Path, after: str | None = None, dry_run: bool = False, chain: bool = True) -> None:
    """``chain=False``: the job does not submit a successor (nodes without ``oarsub``; use oar/cds_driver.sh)."""
    from src.phase3.cluster import _setup_lines, load_config

    cfg = load_config()
    res = cfg["resources"]["download"]  # its own "python" may override the global one (download env)
    logs = (out / "_state" / "logs").resolve()
    logs.mkdir(parents=True, exist_ok=True)
    args = ("run --chain" if chain else "run") + f" --out {shlex.quote(str(out.resolve()))}"
    args += f" --raw-dir {shlex.quote(str(raw_dir.resolve()))}"
    args += f" --budget-hours {res.get('budget_hours', 23)}"
    scheduler = cfg.get("scheduler", "oar")
    if scheduler == "oar":
        head = ["#!/bin/bash", "#OAR -n cds_chain", f"#OAR -l {res['oar']},walltime={res['walltime']}",
                f"#OAR -O {logs}/cds_chain.%jobid%.out", f"#OAR -E {logs}/cds_chain.%jobid%.err",
                "export P3_NUM_CPUS=1"]
        if cfg.get("queue"):
            head.append(f"#OAR -q {cfg['queue']}")
        if res.get("property"):
            head.append(f"#OAR -p {res['property']}")
        script = out / "_state" / "cds_chain.oar.sh"
        command = ["oarsub", "-S", str(script.resolve())] + (["-a", after] if after else [])
        run_line = f'{res.get("python", cfg.get("python", "python"))} -m src.download.chain {args}'
    elif scheduler == "slurm":
        head = ["#!/bin/bash", "#SBATCH --job-name=cds_chain", f"#SBATCH --time={res['walltime']}",
                "#SBATCH --cpus-per-task=1", f"#SBATCH --output={logs}/cds_chain.%j.out",
                f"#SBATCH --error={logs}/cds_chain.%j.err", "export P3_NUM_CPUS=1"]
        if cfg.get("queue"):
            head.append(f"#SBATCH --partition={cfg['queue']}")
        script = out / "_state" / "cds_chain.slurm.sh"
        command = ["sbatch"] + ([f"--dependency=afterany:{after}"] if after else []) + [str(script.resolve())]
        run_line = f'{res.get("python", cfg.get("python", "python"))} -m src.download.chain {args}'
    else:
        raise SystemExit(f"unknown scheduler {scheduler!r}")
    script.write_text("\n".join(head + _setup_lines(cfg) + [run_line]) + "\n")
    script.chmod(0o755)
    log("submit: " + " ".join(shlex.quote(c) for c in command))
    if not dry_run:
        subprocess.run(command, check=True)


# ---------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------
def cmd_plan(a) -> None:
    jobs = make_plan(a.start, a.end, a.streams, a.max_fields)
    if a.check_costs:
        c = client()
        for job in jobs:
            reply = c.estimate_costs(job["dataset"], job["request"])
            job["cost"] = reply.get("cost")
            if reply.get("cost") is not None and reply.get("limit") is not None and reply["cost"] > reply["limit"]:
                raise SystemExit(f"{job['name']}: cost {reply['cost']} > limit {reply['limit']}")
    path = a.out / "_state" / "plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jobs, indent=1))
    table = pd.DataFrame([{"source": j["source"], "stream": j["stream"] or "invariant", "fields": j["fields"]}
                          for j in jobs])
    summary = table.groupby(["source", "stream"], sort=False).agg(requests=("fields", "size"),
                                                                  fields=("fields", "sum"))
    cerra_fields = table.loc[table["source"] == "cerra", "fields"]
    print(summary.to_string())
    print(f"{len(jobs)} requests -> {path}")
    print(f"largest CERRA raw file ~{1.7e-3 * cerra_fields.max():.0f} GB (before cropping), CERRA total "
          f"~{1.7e-3 * cerra_fields.sum() / 1e3:.1f} TB transferred" if len(cerra_fields) else "")


def cmd_status(a) -> None:
    state = State(a.out)
    plan = load_plan(a.out)
    done = [j for j in plan if is_done(j, a.out)]
    print(f"{len(done)} of {len(plan)} requests done")
    print(f"current: {state.data.get('current')}")
    lock = state.dir / "lock.json"
    if lock.exists():
        info = json.loads(lock.read_text())
        print(f"worker: {info['owner']}, heartbeat {time.time() - info['heartbeat']:.0f} s ago")
    else:
        print("worker: none")
    for name, msg in state.data["failed"].items():
        print(f"failed ({state.data['attempts'].get(name, 0)}x): {name}: {msg[:300]}")
    if (state.dir / "STOP").exists():
        print("STOP file present")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(q):
        q.add_argument("--out", type=Path, default=DEFAULT_OUT)
        return q

    q = common(sub.add_parser("plan"))
    q.add_argument("--start", default=START)
    q.add_argument("--end", default=END)
    q.add_argument("--streams", nargs="+", choices=list(STREAMS), default=None)
    q.add_argument("--max-fields", type=int, default=None, help="cap per request (limits the raw CERRA file size)")
    q.add_argument("--check-costs", action="store_true", help="ask the CDS costing API for every request")
    common(sub.add_parser("status"))
    q = common(sub.add_parser("run"))
    q.add_argument("--raw-dir", type=Path, default=None, help="default <out>/_raw")
    q.add_argument("--budget-hours", type=float, default=None)
    q.add_argument("--after", default=None, help="job id of the predecessor (its lock may be taken over)")
    q.add_argument("--chain", action="store_true", help="submit a successor job first")
    q = common(sub.add_parser("submit"))
    q.add_argument("--raw-dir", type=Path, default=None)
    q.add_argument("--dry-run", action="store_true")
    q.add_argument("--no-chain", action="store_true", help="no successor job (compute nodes without oarsub)")
    common(sub.add_parser("stop"))
    a = p.parse_args(argv)
    a.out = a.out.expanduser()
    raw_dir = (getattr(a, "raw_dir", None) or a.out / "_raw")
    if a.command == "plan":
        cmd_plan(a)
    elif a.command == "status":
        cmd_status(a)
    elif a.command == "run":
        work(a.out, raw_dir, a.budget_hours, a.after, a.chain)
    elif a.command == "submit":
        load_plan(a.out)
        submit_job(a.out, raw_dir, dry_run=a.dry_run, chain=not a.no_chain)
    elif a.command == "stop":
        (State(a.out).dir / "STOP").touch()
        print("STOP written: the worker stops after its current step, no new job. Delete the file to resume.")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
