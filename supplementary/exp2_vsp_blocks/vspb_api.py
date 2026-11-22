#!/usr/bin/env python3
"""VSP blocks runner for closed models over an OpenAI-compatible chat endpoint (gp1118 experiment 2).
usage: vspb_api.py --config API_MODEL_JSON --env ENV_FILE --key-var NAME --tag T --out DIR [--modes img,text] [--limit N] [--proxy URL]
Same items, prompts and output layout as vspb_run.py. Decoding = the model's formal API config (provider default: no sampling fields;
budget field from the config) with budgets 16384 (task1/task1r/task4) and 32768 (task-main), as for the thinking models.
The key is read from ENV_FILE and never printed. Each item is retried up to 6 times on transport/5xx errors; failures are left
unwritten (a rerun fills them). Usage per call is appended to OUT/api-usage.jsonl.
"""
import argparse, json, os, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from vspb_prompts import sequence, check_reverse
from vspb_run import messages, all_requests


def main():
    ap = argparse.ArgumentParser()
    for k in ('--config', '--env', '--key-var', '--tag', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--modes', default='img,text'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--proxy', default='')
    ap.add_argument('--concurrency', type=int, default=0); ap.add_argument('--endpoint', default=''); ap.add_argument('--model-name', default='')
    a = ap.parse_args(); cfg = json.load(open(a.config)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); check_reverse()
    key = next(l.split('=', 1)[1].strip().strip('"').strip("'") for l in open(a.env) if l.strip().startswith(a.key_var + '='))
    endpoint = a.endpoint or cfg['endpoint']; model = a.model_name or cfg['model_id']; field = cfg.get('api_budget_field', 'max_completion_tokens')
    gen = cfg.get('api_generation') or {}
    path = lambda it, m: out / it['task'] / m / f"level{it['level']}" / f"{it['id']}.json"
    todo = [r for r in all_requests(a.modes.split(',')) if not path(r[1], r[2]).exists()]
    if a.limit: todo = todo[:a.limit]
    print(time.strftime('%F %T'), a.tag, len(todo), 'to run', flush=True)
    (out / f'manifest-{a.tag}.json').write_text(json.dumps(dict(tag=a.tag, config=os.path.abspath(a.config), model=model, endpoint=endpoint,
        budget_field=field, budgets='16384 / 32768 (task-main)', api_generation=gen, started=time.strftime('%F %T'), host=os.uname().nodename), indent=1))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({'https': a.proxy, 'http': a.proxy} if a.proxy else {}))
    lock = threading.Lock(); done = [0]

    def call(r):
        k, it, m = r
        body = dict(model=model, messages=messages(sequence(it['task'], m, it['level'], it['id'], it.get('color'))), **gen)
        body[field] = 32768 if it['task'] == 'task-main' else 16384
        data = json.dumps(body).encode()
        for att in range(6):
            try:
                req = urllib.request.Request(endpoint, data=data, headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
                t0 = time.time(); resp = json.load(opener.open(req, timeout=cfg.get('timeout_seconds', 1800)))
                ch = resp['choices'][0]; text = ch['message'].get('content') or ''
                p = path(it, m); p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(dict(idx=k, key=it['key'], probe=it['probe'], task=it['task'], mode=m, level=it['level'], id=it['id'],
                                             text=text, finish_reason=ch.get('finish_reason'), output_tokens=(resp.get('usage') or {}).get('completion_tokens'),
                                             prompt_tokens=(resp.get('usage') or {}).get('prompt_tokens'), attempt=att + 1, seconds=round(time.time() - t0, 1)), ensure_ascii=False))
                with lock:
                    with open(out / 'api-usage.jsonl', 'a') as f: f.write(json.dumps(dict(key=it['key'], mode=m, usage=resp.get('usage'), t=time.strftime('%F %T'))) + '\n')
                    done[0] += 1
                    if done[0] % 50 == 0: print(time.strftime('%F %T'), a.tag, done[0], 'done', flush=True)
                return
            except urllib.error.HTTPError as e:
                msg = e.read()[:300].decode('utf8', 'replace')
                print(time.strftime('%F %T'), 'HTTP', e.code, it['key'], m, msg.replace(key, '***'), flush=True)
                if e.code in (400, 401, 403, 404): return
            except Exception as e:
                print(time.strftime('%F %T'), 'ERR', it['key'], m, type(e).__name__, str(e)[:200].replace(key, '***'), flush=True)
            time.sleep(min(60, 5 * 2 ** att))
    with ThreadPoolExecutor(a.concurrency or cfg.get('concurrency', 8)) as ex: list(ex.map(call, todo))
    print(time.strftime('%F %T'), a.tag, 'finished', done[0], 'written', flush=True)


if __name__ == '__main__':
    main()
