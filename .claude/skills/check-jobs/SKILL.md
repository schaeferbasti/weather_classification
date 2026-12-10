---
name: check-jobs
description: Status report of everything the user runs on the calculco OAR cluster, across ALL repositories (weather_classification, SelectArena, ...): current jobs grouped by repository and array, jobs that ended in the last days with their outcome (completed / failed / timeout / killed) and log paths, the user's CPU/GPU usage vs. the pool they may use, what other users run and wait for, consumption and Karma, disk quota, and long-running front-end processes (e.g. download drivers). Use when the user asks "check the jobs", "what is running", "cluster status", "how much am I using", "are GPUs free", "did my jobs finish/fail".
---

# check-jobs (calculco, OAR 2.5)

Read-only status check. **Never change anything** (`oarsub`, `oardel`, `oarhold`, `oarresume`, reruns, killing
processes) without the user's OK: this skill only reports and suggests. Calculco rules (from `~/CLAUDE.md`): ask before
submitting any job and state resources + walltime; no heavy work on the front end.

## 1. Context

For every repository that has current or recent jobs (the script groups by git root of the launch directory), read its
local notes if present (`HANDOFF.md`; `grep -n '^## ' HANDOFF.md`, then the newest 2-3 sections) and the auto-memory
notes. Extract:
- which array/job ids belong to which run, so the report uses names instead of bare ids;
- failures already handled (reruns, known broken nodes such as **chimay31: GPUs invisible to jobs**, test jobs), so
  they are not reported as new problems;
- what should be running in the background (e.g. the weather CDS download driver `oar/cds_driver.sh` on the front end
  and its `cds_chain` job; check progress with `~/venvs/weather/bin/python -m src.download.chain status` in that repo);
- next steps that depend on jobs finishing (e.g. "submit `--stage score` when the selection is done").

## 2. Collect

```bash
python3 ~/.claude/skills/check-jobs/scripts/cluster_status.py              # last 3 days
python3 ~/.claude/skills/check-jobs/scripts/cluster_status.py --days 7 --failed-max 20
```

Takes a few seconds (one `oarstat -J`, one `oarstat -J --gantt` over the window, bulk `oarstat -f -J -j ...` for the
ended jobs, `oarstat --accounting`, `quota -s`, `ps`). Output sections:
1. **My current jobs** by repository -> array (job name, id range, state counts, cores/GPUs in use, walltime, longest
   running); `!` marks jobs waiting > 24 h.
2. **My ended jobs** in the window by repository -> array: outcome counts, duration median/max, last end time, and for
   every non-COMPLETED job its node and stderr file.
   Outcomes: `COMPLETED`; `FAILED(exit n)`; `TIMEOUT` (WALLTIME event); `CANCELLED` (oardel); `KILLED_9(OOM?)` =
   SIGKILL, only a *guess* for out-of-memory (also manual kills): confirm in the stderr; `NODE_FAIL`; `COMPLETED?` =
   terminated without exit code. OAR stores the raw wait status; the script decodes it.
3. **Resources now**: alive cores/GPUs; **my allowed pool** = resources with `dedicated` in the values the admission
   rule adds to my jobs (currently NO, LISIC, CornelIA, VISU), not desktop/drain, and how much of it is free; my usage
   (cores, GPUs, besteffort); a table of all users with running cores/GPUs and waiting jobs (requested cores); per GPU
   node busy/total GPUs and cores.
   **There is no queryable per-user CPU/GPU quota on calculco** (OAR quotas are configured root-only; jobs only show
   `quota_ok`). Say so; the practical limits are the pool, fairness towards others, and Karma.
4. **Accounting** (asked/used core-time over the window, Karma), **disk quota** of `$HOME`, and my **front-end
   processes** running > 10 min (desktop/VS Code/shell processes hidden).

If something looks wrong (empty output, odd states), inspect raw records: `oarstat -f -J -j <id>`,
`oarstat -J --gantt "<from>, <to>"`, `oarnodes <host>`.

## 3. Interpret (what the script cannot)

- **Failures**: for every non-COMPLETED job not already handled in the notes, read the end of its stderr file and
  classify: Python traceback -> bug (show the error, no blind rerun); `CUDA is not available` / `No devices found` ->
  GPU not given to the job (wrong request or broken node; GPU jobs need a whole GPU `/host=1/gpu=1` plus
  `-p "gpumodel<>'' AND host<>'chimay31'"`); TIMEOUT -> longer walltime or smaller tasks; KILLED_9 -> check for OOM;
  NODE_FAIL / file-system errors -> infrastructure, suggest a rerun (exclude the node with
  `-p "network_address<>'<node>'"` if it repeats). Several failures on one node: broken node **or** simply where the
  first tasks ran; compare with completions there.
- **Arrays**: estimate progress (done / total) and a rough finish time from the median duration of finished tasks and
  the number running in parallel; say that it is rough (OAR starts what fits; the order of tasks may differ in length).
- **Usage and fairness**: put my share of the pool and of the GPUs next to the others'. If others wait (section 3,
  waiting jobs) while I hold a large share, say so and suggest `oarhold` on my waiting subjobs or fewer in parallel;
  if the pool is idle, say that more could run. Besteffort jobs of others can be preempted by mine.
- **Front end**: expected background processes present (e.g. the download driver)? If one is missing while its work is
  unfinished, say so and give the start command from the notes; do not restart it without the user's OK.

## 4. Report (concise, in the terminal)

1. One-line overall status.
2. Per repository: runs with done/running/waiting and a rough finish time; background processes.
3. Ended in the window: completions per run, new failures with classification and suggested action; known/handled ones
   in one line.
4. Resources: my cores/GPUs vs. my pool and the free part; top other users; waiting jobs of others; Karma; disk.
5. Suggestions and next steps (from the notes). Ask before doing any of them.

If the user approves changes, apply them and append a short dated entry to the repository's `HANDOFF.md`.
