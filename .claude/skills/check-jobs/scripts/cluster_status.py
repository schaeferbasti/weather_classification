#!/usr/bin/env python3
"""Read-only status of the calculco OAR cluster for one user, across all repositories.

    python3 ~/.claude/skills/check-jobs/scripts/cluster_status.py [--days 3] [--user USER] [--failed-max 8]

Sections: (1) my current jobs grouped by repository and array, (2) my jobs that ended in the last --days days with
their outcome, (3) resources: my usage, what I am allowed to use, what others use, (4) accounting (consumption,
Karma), disk quota, and my long-running front-end processes.

Only read-only commands: oarstat -J, oarstat -J --gantt, oarstat -f -J -j ..., oarstat --accounting, quota, ps.
Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import collections
import getpass
import json
import os
import re
import statistics
import subprocess
import time
from datetime import datetime, timedelta

RUNNING = {"Running", "Launching", "Finishing", "toLaunch"}
ENDED = {"Terminated", "Error"}


def sh(cmd: list[str], timeout: int = 120) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def oar_json(cmd: list[str]) -> dict:
    out = sh(cmd)
    try:
        return json.loads(out) if out.strip() else {}
    except json.JSONDecodeError:
        return {}


def hfmt(seconds: float) -> str:
    seconds = int(max(0, seconds))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    return f"{d}d{h:02d}h" if d else (f"{h}h{m:02d}" if h else f"{m}m")


_repo_cache: dict[str, str] = {}


def repo_of(path: str | None) -> str:
    """Git root of the launch directory (falls back to the directory itself)."""
    if not path:
        return "?"
    if path in _repo_cache:
        return _repo_cache[path]
    p = path
    while p and p != "/":
        if os.path.exists(os.path.join(p, ".git")):
            break
        p = os.path.dirname(p)
    root = p if p and p != "/" else path
    _repo_cache[path] = root.replace(os.path.expanduser("~"), "~")
    return _repo_cache[path]


def gpu_key(r: dict):
    try:
        dev = int(r.get("gpudevice") if r.get("gpudevice") is not None else -1)
    except (TypeError, ValueError):
        dev = -1
    return (r.get("host") or r.get("network_address"), dev) if r.get("gpumodel") and dev >= 0 else None


def usage(res_ids, res) -> tuple[int, int]:
    rs = [res[i] for i in res_ids if i in res]
    return len(rs), len({k for k in (gpu_key(r) for r in rs) if k})


def walltime_of(message: str) -> str:
    m = re.search(r"W=([0-9:]+)", message or "")
    return m.group(1) if m else "?"


def requested_cores(message: str) -> int:
    m = re.search(r"R=(\d+)", message or "")
    return int(m.group(1)) if m else 0


def outcome(job: dict) -> str:
    """Normalised end state of a finished job (from the full record of oarstat -f -J)."""
    events = {e.get("type", "") for e in job.get("events", []) or []}
    code = job.get("exit_code")
    if any("WALLTIME" in e for e in events):
        return "TIMEOUT"
    if any("FRAG_JOB_REQUEST" in e or "DELETE" in e for e in events):
        return "CANCELLED"
    if any("SUSPECT" in e or "ERROR" in e.upper() and "NODE" in e.upper() for e in events):
        return "NODE_FAIL"
    if code is None:
        return "ERROR(no exit code)" if job.get("state") == "Error" else "COMPLETED?"
    code = int(code)
    if code == 0:
        return "COMPLETED"
    if code & 0x7F:  # killed by a signal (raw wait status)
        sig = code & 0x7F
        return f"KILLED_{sig}" + ("(OOM?)" if sig == 9 else "")
    return f"FAILED(exit {code >> 8})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=3)
    ap.add_argument("--user", default=getpass.getuser())
    ap.add_argument("--failed-max", type=int, default=8, help="failed jobs listed per array")
    a = ap.parse_args()
    me, now = a.user, time.time()
    start = datetime.fromtimestamp(now - a.days * 86400)
    print(f"# calculco OAR status for {me}, {datetime.now():%Y-%m-%d %H:%M} (window: last {a.days:g} days)")

    current = oar_json(["oarstat", "-J"])  # all users, current jobs
    gantt = oar_json(["oarstat", "-J", "--gantt",
                      f"{start:%Y-%m-%d %H:%M:%S}, {datetime.now() + timedelta(minutes=1):%Y-%m-%d %H:%M:%S}"])
    res = {int(r["resource_id"]): r for r in gantt.get("resources", [])}
    if not current and not gantt:
        print("oarstat returned nothing (not on the OAR front end?)")
        return

    # ---------------------------------------------------------------- 1. my current jobs
    mine = [j for j in current.values() if j.get("owner") == me]
    groups: dict = collections.defaultdict(list)
    for j in mine:
        key = (repo_of(j.get("launchingDirectory")), j.get("array_id") or j.get("Job_Id"), j.get("name") or "")
        groups[key].append(j)
    print(f"\n## 1. My current jobs: {len(mine)} "
          f"({sum(j['state'] in RUNNING for j in mine)} running, "
          f"{sum(j['state'] == 'Waiting' for j in mine)} waiting, "
          f"{sum(j['state'] == 'Hold' for j in mine)} on hold)")
    for repo in sorted({k[0] for k in groups}):
        print(f"\n### {repo}")
        for key in sorted((k for k in groups if k[0] == repo), key=lambda k: k[1]):
            jobs = groups[key]
            states = collections.Counter(j["state"] for j in jobs)
            run = [j for j in jobs if j["state"] in RUNNING]
            cores, gpus = usage([i for j in run for i in j.get("assigned_resources", [])], res)
            ids = sorted(int(j["Job_Id"]) for j in jobs)
            span = f"{ids[0]}" if len(ids) == 1 else f"{ids[0]}-{ids[-1]}"
            oldest = min((j.get("startTime") or now for j in run), default=None)
            extra = f", longest running {hfmt(now - oldest)}" if oldest else ""
            types = {t for j in jobs for t in (j.get("types") or [])}
            print(f"- {key[2] or '(no name)'} [array {key[1]}, jobs {span}]: "
                  + ", ".join(f"{n} {s}" for s, n in states.most_common())
                  + f"; using {cores} cores, {gpus} GPUs; walltime {walltime_of(jobs[0].get('message'))}{extra}"
                  + (f"; types {sorted(types)}" if types else ""))
            stale = [j for j in jobs if j["state"] == "Waiting" and now - (j.get("submissionTime") or now) > 86400]
            if stale:
                print(f"  ! {len(stale)} waiting for more than 24 h")

    # ---------------------------------------------------------------- 2. my finished jobs
    ended = [j for j in gantt.get("jobs", {}).values()
             if j.get("user") == me and j.get("state") in ENDED and (j.get("stop_time") or 0) >= now - a.days * 86400]
    full: dict = {}
    ids = [str(j["job_id"]) for j in ended]
    for i in range(0, len(ids), 200):
        args = ["oarstat", "-f", "-J"] + [x for jid in ids[i:i + 200] for x in ("-j", jid)]
        full.update(oar_json(args))
    print(f"\n## 2. My jobs that ended in the last {a.days:g} days: {len(ended)}")
    fgroups: dict = collections.defaultdict(list)
    for j in ended:
        f = full.get(str(j["job_id"]), {})
        if f.get("stopTime"):  # the gantt may give the planned stop of a job that has just ended
            j["start_time"], j["stop_time"] = f.get("startTime") or j.get("start_time"), f["stopTime"]
        if j["stop_time"] > now + 60:
            continue
        key = (repo_of(j.get("launching_directory")), f.get("array_id") or j["job_id"], j.get("job_name") or "")
        fgroups[key].append((j, f))
    for repo in sorted({k[0] for k in fgroups}):
        print(f"\n### {repo}")
        for key in sorted((k for k in fgroups if k[0] == repo), key=lambda k: -max(j['stop_time'] for j, _ in fgroups[k])):
            items = fgroups[key]
            outs = collections.Counter(outcome(f) if f else "?" for _, f in items)
            durs = [j["stop_time"] - j["start_time"] for j, _ in items if j.get("start_time")]
            if not items:
                continue
            last = max(j["stop_time"] for j, _ in items)
            print(f"- {key[2] or '(no name)'} [array {key[1]}]: "
                  + ", ".join(f"{n} {s}" for s, n in outs.most_common())
                  + (f"; duration median {hfmt(statistics.median(durs))}, max {hfmt(max(durs))}" if durs else "")
                  + f"; last ended {datetime.fromtimestamp(last):%a %d %H:%M}")
            bad = [(j, f) for j, f in items if f and outcome(f) != "COMPLETED"]
            for j, f in bad[:a.failed_max]:
                err = (f.get("stderr_file") or "").replace("%jobid%", str(j["job_id"]))
                print(f"  - job {j['job_id']} {outcome(f)} on {','.join(sorted(set(j.get('network_address', []))))}: {err}")
            if len(bad) > a.failed_max:
                print(f"  - ... {len(bad) - a.failed_max} more not completed")

    # ---------------------------------------------------------------- 3. resources
    props = " ".join(j.get("properties", "") for j in mine[:50]) or " ".join(
        f.get("properties", "") for f in list(full.values())[:50])
    allowed_ded = set(re.findall(r"dedicated\s*=\s*'([^']+)'", props)) or {"NO"}
    alive = {i: r for i, r in res.items() if r.get("state") == "Alive"}
    pool = {i: r for i, r in alive.items() if r.get("dedicated") in allowed_ded
            and r.get("desktop_computing", "NO") == "NO" and r.get("drain", "NO") == "NO"}
    busy_by: dict = collections.defaultdict(list)
    best_by: dict = collections.defaultdict(int)
    for j in current.values():
        if j.get("state") in RUNNING:
            busy_by[j["owner"]] += j.get("assigned_resources", [])
            if "besteffort" in (j.get("types") or []):
                best_by[j["owner"]] += len(j.get("assigned_resources", []))
    busy_ids = {i for v in busy_by.values() for i in v}
    pool_gpus = {k for k in (gpu_key(r) for r in pool.values()) if k}
    busy_gpus = {k for k in (gpu_key(res[i]) for i in busy_ids if i in res) if k}
    my_c, my_g = usage(busy_by.get(me, []), res)
    print("\n## 3. Resources (now)")
    print(f"- Cluster: {len(alive)} cores alive of {len(res)} "
          f"({len(res) - len(alive)} absent/suspected/dead), "
          f"{len({k for k in (gpu_key(r) for r in alive.values()) if k})} GPUs alive")
    print(f"- Allowed for me (dedicated in {sorted(allowed_ded)}, not desktop/drain): {len(pool)} cores, "
          f"{len(pool_gpus)} GPUs on {len({r['host'] for r in pool.values()})} nodes; "
          f"free right now: {len(set(pool) - busy_ids)} cores, {len(pool_gpus - busy_gpus)} GPUs")
    print("  No per-user core/GPU quota is queryable here (OAR quotas are root-only; jobs only show `quota_ok`). "
          "Priority between users = Karma (fair share, section 4).")
    print(f"- Me: {my_c} cores ({100 * my_c / max(1, len(pool)):.0f} % of my pool), {my_g} GPUs"
          + (f"; {best_by[me]} cores besteffort" if best_by.get(me) else ""))
    waiting = collections.defaultdict(lambda: [0, 0])
    for j in current.values():
        if j.get("state") in ("Waiting", "Hold"):
            waiting[j["owner"]][0] += 1
            waiting[j["owner"]][1] += requested_cores(j.get("message"))
    rows = []
    for user, rids in busy_by.items():
        c, g = usage(rids, res)
        rows.append((c, g, user))
    print("- By user (running cores / GPUs / waiting jobs, requested cores):")
    for c, g, user in sorted(rows, reverse=True)[:15]:
        w = waiting.get(user, [0, 0])
        tag = " <- me" if user == me else ""
        be = f", {best_by[user]} besteffort" if best_by.get(user) else ""
        print(f"    {user:14s} {c:5d} cores {g:3d} GPUs{be}; waiting {w[0]} jobs ({w[1]} cores){tag}")
    others_wait = {u: w for u, w in waiting.items() if u not in busy_by}
    for user, w in sorted(others_wait.items(), key=lambda x: -x[1][0])[:5]:
        print(f"    {user:14s}     0 cores   0 GPUs; waiting {w[0]} jobs ({w[1]} cores)")
    by_host = collections.defaultdict(lambda: [0, 0])
    for i, r in pool.items():
        by_host[r["host"]][0] += 1
        by_host[r["host"]][1] += i in busy_ids
    gpu_hosts = sorted({k[0] for k in pool_gpus})
    if gpu_hosts:
        print("- GPU nodes in my pool (busy/total GPUs, busy/total cores):")
        for h in gpu_hosts:
            tot = {k for k in pool_gpus if k[0] == h}
            print(f"    {h}: GPUs {len(tot & busy_gpus)}/{len(tot)}, cores {by_host[h][1]}/{by_host[h][0]}")

    # ---------------------------------------------------------------- 4. accounting, disk, front end
    print("\n## 4. Accounting, disk, front-end processes")
    acc = sh(["oarstat", "-u", me, "--accounting",
              f"{start:%Y-%m-%d}, {datetime.now() + timedelta(days=1):%Y-%m-%d}"])
    for line in acc.splitlines():
        if re.search(r"Asked consumption|Used consumption|Last Karma", line):
            print("- " + re.sub(r"\s+", " ", line.strip()))
    print("  (consumption = core-time over the window; Karma: higher = lower priority vs. other users)")
    q = [ln for ln in sh(["quota", "-s"]).splitlines() if ln.strip()]
    for ln in q[1:]:
        f = ln.split()
        if len(f) >= 4 and f[1][:1].isdigit():
            print(f"- Disk quota {f[0]}: used {f[1]}, quota {f[2]}, hard limit {f[3]}")
    ps = sh(["ps", "-u", me, "-o", "pid=,etimes=,args="])
    procs = []
    for line in ps.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, et, args = parts
        if int(et) < 600 or re.match(r"^-?(ba)?sh$|^/bin/(ba)?sh$|^\(sd-pam\)|^sshd:|^tmux|^screen", args) or re.search(
                r"systemd|pipewire|wireplumber|dbus-daemon|vscode-server|claude|cluster_status|gvfs|xdg-", args):
            continue
        procs.append(f"    pid {pid}, up {hfmt(int(et))}: {args[:150]}")
    print(f"- My processes on this front end ({os.uname().nodename}) running > 10 min "
          f"(desktop/VS Code/shell processes hidden): {len(procs)}")
    print("\n".join(procs[:15]))


if __name__ == "__main__":
    main()
