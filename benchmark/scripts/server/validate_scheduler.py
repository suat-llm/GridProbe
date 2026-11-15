#!/usr/bin/env python3
"""Wait for free GPUs (never GPU 2) and run the vLLM VALIDATION only: per model a preflight plus the
smoke-question runs (vjob.sh), then throughput probes, then the HF-vs-vLLM report. Never starts formal runs.
A GPU counts as free when another process uses < 1.5 GB on it for two consecutive checks.
Status: logs/vvalidate.status.json; finished marker: logs/vvalidate.DONE.
"""
import json, os, subprocess, time
R = '/path/to/gridprobe-workdir'
ALLOWED = [0, 1, 3, 4, 5, 6, 7]
POLL, COOLDOWN, MAX_WAIT_DAYS = 60, 600, 7
JOBS = [('Qwen/Qwen3-VL-8B-Thinking', 2), ('zai-org/GLM-4.1V-9B-Thinking', 2), ('Qwen/Qwen3-8B:thinking', 2),
        ('Qwen/Qwen3-VL-32B-Instruct', 4), ('Qwen/Qwen3.6-27B:nothink', 4), ('Qwen/Qwen3-32B:nothink', 4),
        ('Qwen/Qwen3.5-9B:nothink', 2), ('google/gemma-4-12b-it', 2),
        ('Qwen/Qwen3-VL-8B-Instruct', 1), ('OpenGVLab/InternVL3_5-8B-HF', 1), ('openbmb/MiniCPM-V-4_6', 1),
        ('Qwen/Qwen2.5-VL-7B-Instruct', 1), ('Qwen/Qwen3-8B:nothink', 1)]
PROBES = [('Qwen/Qwen3-VL-8B-Thinking', 2, 'E12', 'vlm', 8), ('Qwen/Qwen3-VL-8B-Thinking', 2, 'E0', 'vlm', 8),
          ('zai-org/GLM-4.1V-9B-Thinking', 2, 'E0', 'vlm', 8), ('Qwen/Qwen3-8B:thinking', 2, 'E12', 'text', 8),
          ('Qwen/Qwen3-VL-8B-Instruct', 1, 'E0', 'vlm', 20), ('Qwen/Qwen3-VL-8B-Instruct', 1, 'E12', 'vlm', 20),
          ('Qwen/Qwen3-VL-32B-Instruct', 4, 'E0', 'vlm', 20)]
slug = lambda m: m.replace('/', '--').replace(':', '@')


def used_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return {int(i): int(u) for i, u in (line.split(',') for line in out.strip().splitlines())}


def probe_cmd(model, task, lst, copies):
    out = f'{R}/code/reports/vllm/throughput/{slug(model)}-{task}.json'
    cmd = (f'source {R}/env.sh && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && cd {R}/code && {R}/envs/vllm/bin/python -B scripts/vllm_throughput_probe.py '
           f'--config-root {R}/vllm-config --model "{model}" --task {task} --list {lst} --copies {copies} --out {out}')
    return cmd, out


def main():
    tasks = [dict(kind='job', name=m, tp=tp, cmd=f'{R}/setup/vjob.sh {{gpus}} "{m}"') for m, tp in JOBS]
    tasks += [dict(kind='probe', name=f'{m} {t}', tp=tp, cmd=probe_cmd(m, t, l, c)[0], out=probe_cmd(m, t, l, c)[1]) for m, tp, t, l, c in PROBES]
    for t in tasks: t.update(state='PENDING', attempts=0, not_before=0)
    running, mine, seen_free, started = {}, set(), {}, time.time()
    while True:
        now = time.time(); used = used_mib()
        free_now = {g for g in ALLOWED if used.get(g, 99999) < 1500 and g not in mine}
        seen_free = {g: seen_free.get(g, 0) + 1 if g in free_now else 0 for g in ALLOWED}
        free = sorted(g for g in free_now if seen_free[g] >= 2)
        for pid, (proc, t, gpus) in list(running.items()):
            if proc.poll() is None: continue
            mine -= set(gpus); del running[pid]; code = proc.returncode
            ok = code == 0 and (t['kind'] == 'job' or os.path.exists(t['out']))
            retry = (t['kind'] == 'job' and code == 10) or (t['kind'] == 'probe' and not ok)
            t['last_exit'] = code
            if ok: t['state'] = 'DONE'
            elif retry and t['attempts'] < 3: t.update(state='PENDING', not_before=now + COOLDOWN)
            else: t['state'] = 'FAILED'
        # Probes wait until every validation job has finished, so they never compete with them.
        jobs_open = any(t['kind'] == 'job' and t['state'] in ('PENDING', 'RUNNING') for t in tasks)
        for t in tasks:
            if t['state'] != 'PENDING' or t['not_before'] > now or (t['kind'] == 'probe' and jobs_open): continue
            if len(free) < t['tp']: continue
            gpus = free[:t['tp']]; free = free[t['tp']:]
            cmd = t['cmd'].replace('{gpus}', ','.join(map(str, gpus)))
            if t['kind'] == 'probe': cmd = f'export CUDA_VISIBLE_DEVICES={",".join(map(str, gpus))} && ' + cmd
            log = open(f"{R}/logs/vvalidate-{slug(t['name']).replace(' ', '_')}.log", 'a')
            proc = subprocess.Popen(['bash', '-c', cmd], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            running[proc.pid] = (proc, t, gpus); mine |= set(gpus); t.update(state='RUNNING', attempts=t['attempts'] + 1, gpus=gpus, started=time.strftime('%H:%M:%S'))
        status = dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'), free_gpus=free, mine=sorted(mine), used_mib=used,
                      tasks=[{k: t.get(k) for k in ('kind', 'name', 'tp', 'state', 'attempts', 'gpus', 'started', 'last_exit')} for t in tasks])
        json.dump(status, open(f'{R}/logs/vvalidate.status.json', 'w'), indent=1)
        if all(t['state'] in ('DONE', 'FAILED') for t in tasks):
            break
        if not running and now - started > MAX_WAIT_DAYS * 86400:
            open(f'{R}/logs/vvalidate.DONE', 'w').write('TIMEOUT waiting for GPUs\n'); return
        time.sleep(POLL)
    cmd = (f'source {R}/env.sh && cd {R}/code && {R}/envs/tf457/bin/python -B scripts/vllm_validation_report.py runs/smoke runs/vllm-smoke '
           f'--probes reports/vllm/throughput --out reports/vllm')
    rep = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True)
    summary = dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'), report_exit=rep.returncode, report=rep.stdout[-500:] + rep.stderr[-1500:],
                   states={t['name']: t['state'] for t in tasks})
    open(f'{R}/logs/vvalidate.DONE', 'w').write(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
