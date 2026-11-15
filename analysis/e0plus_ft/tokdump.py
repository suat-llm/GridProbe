"""Dump per-episode output_tokens of E0+ run dirs (argv: out.jsonl rundir...)."""
import json, sys, glob, os, collections
out = open(sys.argv[1], 'w')
for rd in sys.argv[2:]:
    rid = os.path.basename(rd.rstrip('/'))
    for f in sorted(glob.glob(os.path.join(rd, 'episodes', '*.json'))):
        e = json.load(open(f))
        toks = [t.get('output_tokens') for t in e.get('turns', [])]
        st = collections.Counter(str(t.get('response_status')) for t in e.get('turns', []))
        out.write(json.dumps({'run': rid, 'part': rd, 'base_case_id': e['base_case_id'], 'status': e.get('status'),
            'n_turns': len(toks), 'executed': ''.join(t.get('executed') or '' for t in e.get('turns', [])),
            'toks': toks, 'resp_status': dict(st)}) + '\n')
out.close(); print('ok', sys.argv[1])
