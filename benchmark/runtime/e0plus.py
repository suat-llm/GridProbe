"""E0-plus (v0.8): whole-level solving where the board is shown again every few moves (VAGEN-style interaction).

Same 225 levels, rules, answer format, action cap and outcome scoring as E0. Each turn is one independent request that
shows the CURRENT position (main-skin image, or text) and the actions carried out so far; the model answers 1-3 actions;
they are executed with the game engine; the next turn shows the new position. An episode ends when the puzzle is solved,
when a push leaves it unsolvable (confirmed by the solver), when E0's action cap is used up, or after
ceil(cap / 3) + 3 turns. An answer with no valid action costs its turn and moves nothing. More than 3 actions: only the
first 3 are carried out (recorded). Final scores replay all executed actions with the unchanged E0 scorer (e0_replay).

Every request goes through the frozen backends (vLLM / API) with a regular public question, so run gates, budgets
(E0: 1,024 non-thinking / 32,768 thinking tokens per turn) and record fields are the same as E0. Per run directory:
run-manifest.json, events.jsonl, raw/<turn sample>.json (atomic, one per request), episodes/<case>.json (state after each
turn, so a stopped run resumes at the next turn without re-sending answered turns), images/ (rendered positions).
"""
import json, math, os, sys, time
from pathlib import Path
from .common import ROOT, V07_PROTOCOL, fingerprint, now, read_json, read_jsonl, sha, write_bytes, write_json
from .records import event
from .schemas import e0_replay, actions as clean_actions, parse_response

sys.path.insert(0, str(ROOT / 'shared'))
from soko_engine import Level, SolverLimit  # noqa: E402
from skin_maker import render_map, legend_for  # noqa: E402
import prompts as P  # noqa: E402

PER_TURN = 3
CONDITIONS = {'img_warehouse_line': ('image', 'warehouse', True), 'text': ('text', None, None), 'text_current': ('text', None, None)}
SOURCE = {'text_current': 'text'}  # v0.9 control: same levels and text board as 'text', only the board label differs


def levels(condition, sample_ids=None):
    rows = [r for r in read_jsonl(ROOT / 'data/v06/private/E0-index.jsonl') if r['condition']['name'] == SOURCE.get(condition, condition)]
    if sample_ids is not None:
        keep = set(sample_ids); rows = [r for r in rows if r['base_case_id'] in keep]
    return rows


def turn_limit(cap, k=PER_TURN):
    return math.ceil(int(cap) / k) + 3


def new_episode(ix):
    return dict(base_case_id=ix['base_case_id'], board_id=ix['board_id'], n=ix['n'], k=ix['k'], cap=int(ix['cap']),
                rows=ix['rows'], executed='', turns=[], status='ACTIVE', failures=0)


def state_of(ep):
    L = Level(ep['rows']); p, b = L.player, L.boxes
    for a in ep['executed']:
        p, b, _ = L.step(p, b, a)
    return L, p, b


def question(ep, condition, run_id, turn, k=PER_TURN):
    modality, skin, line = CONDITIONS[condition]
    L, p, b = state_of(ep); rows = L.rows(b, p)
    tag = 'e0plus' if k == 3 else f'e0plus{k}'  # k = 3 keeps the v0.8 sample ids
    sid = f"{ep['base_case_id']}__{tag}_{condition}__t{turn:02d}"
    images = []
    if modality == 'image':
        rel = f'e0plus/{run_id}/{sid}.png'
        render_map(rows, str(ROOT / 'data/public' / rel), skin=skin, line=line)
        images = [rel]
    legend = legend_for(skin) if skin else None
    prompt = (P.prompt_e0plus_current(text='\n'.join(rows), done=ep['executed'], k=k) if condition == 'text_current'
              else P.prompt_e0plus(modality, legend=legend, text='\n'.join(rows), done=ep['executed'], k=k))
    q = dict(sample_id=sid, protocol_id=V07_PROTOCOL, task='E0', base_case_id=f"{ep['base_case_id']}__t{turn:02d}",
             condition=dict(name=tag + '_' + condition, modality=modality, skin=skin, line=line, ruler=False, assistance=f'reshow_every_{k}'),
             prompt=prompt, images=images, max_new_tokens={'instruct': 1024, 'thinking': 32768})
    return q, rows


def apply_turn(ep, answer_text_record, k=PER_TURN):
    """Parse one answer, carry out at most k valid actions, update the episode status."""
    parsed = parse_response(answer_text_record)
    proposed = clean_actions((parsed['answer'] or {}).get('actions')) if isinstance(parsed['answer'], dict) else None
    room = ep['cap'] - len(ep['executed'])
    run = (proposed or '')[:min(k, room)]
    L, p, b = state_of(ep); pushed = False; solved = False; done = ''
    for a in run:
        p, b, kind = L.step(p, b, a); pushed |= kind == 'push'; done += a
        if L.solved(b): solved = True; break
    ep['executed'] += done
    dead = None
    if not solved and pushed:
        try:
            minimum, _ = L.solve(p, b, limit=400000); dead = minimum is None
        except SolverLimit:
            dead = None
    info = dict(proposed=proposed, executed=done, valid=proposed is not None,
                truncated_to_three=bool(proposed and len(proposed) > k), parse_error=parsed['error'])
    if solved: ep['status'] = 'SOLVED'
    elif dead: ep['status'] = 'DEADLOCK'
    elif len(ep['executed']) >= ep['cap']: ep['status'] = 'CAP'
    elif len(ep['turns']) + 1 >= turn_limit(ep['cap'], k): ep['status'] = 'TURN_LIMIT'
    return info


def score_episode(ep):
    L = Level(ep['rows'])
    r = e0_replay(L, ep['executed'] or None, ep['cap'])
    if not ep['executed']:
        r['outcome'] = 'no_output' if not any(t['valid'] for t in ep['turns']) else 'no_push'
    return dict(base_case_id=ep['base_case_id'], board_id=ep['board_id'], n=ep['n'], k=ep['k'], cap=ep['cap'], status=ep['status'],
                turns=len(ep['turns']), invalid_turns=sum(not t['valid'] for t in ep['turns']), moves=len(ep['executed']),
                executed=ep['executed'], **{k: r[k] for k in ('success', 'outcome', 'solved_at', 'dead_at', 'dead_type', 'n_pushes')})


def run(model_config, backend, *, condition, run_id, directory, config_root, scope_check, sample_ids=None, max_turn_batches=None, k=PER_TURN):
    directory = Path(directory); (directory / 'raw').mkdir(parents=True, exist_ok=True); (directory / 'episodes').mkdir(exist_ok=True)
    eps_dir = directory / 'episodes'
    episodes = {}
    for ix in levels(condition, sample_ids):
        path = eps_dir / f"{ix['base_case_id']}.json"
        episodes[ix['base_case_id']] = read_json(path) if path.exists() else new_episode(ix)
    manifest = directory / 'run-manifest.json'
    if not manifest.exists():
        write_json(manifest, dict(run_id=run_id, kind='E0-plus', model_id=model_config['model_id'], revision=model_config['revision'],
                                  condition=condition, actions_per_turn=k, levels=sorted(episodes), created_at=now(),
                                  code_sha256={f: sha(ROOT / f) for f in ('runtime/e0plus.py', 'shared/prompts.py', 'runtime/schemas.py')},
                                  rule=f'at most {k} actions per turn; turn limit ceil(cap/{k})+3; stop on solved / solver-confirmed deadlock / cap'), immutable=True)
    batch = int(model_config.get('batch_size', 64)); rounds = 0
    while True:
        active = [e for e in episodes.values() if e['status'] == 'ACTIVE']
        if not active or (max_turn_batches is not None and rounds >= max_turn_batches): break
        for start in range(0, len(active), batch):
            chunk = active[start:start + batch]
            scope_check()
            qs = [question(e, condition, run_id, len(e['turns']) + 1, k)[0] for e in chunk]
            for q in qs: event(directory, 'STARTED', run_id=run_id, sample_id=q['sample_id'], repeat=0, public_fingerprint=fingerprint(q))
            results = backend.generate_many(qs, stage='formal', repeats=[0] * len(qs))
            for e, q, res in zip(chunk, qs, results):
                if isinstance(res, BaseException):
                    event(directory, 'UNKNOWN', run_id=run_id, sample_id=q['sample_id'], repeat=0, error_category=type(res).__name__, error_message=str(res)[:500])
                    e['failures'] += 1
                    if e['failures'] >= 3: e['status'] = 'UNKNOWN'
                else:
                    record = dict(res, source='real', run_id=run_id, sample_id=q['sample_id'], repeat=0, task='E0', question=q,
                                  input_fingerprint=fingerprint(q), image_sha256=[sha(ROOT / 'data/public' / i) for i in q['images']], finished_at=now())
                    write_bytes(directory / 'raw' / f"{q['sample_id']}.json", (json.dumps(record, ensure_ascii=False, default=str) + '\n').encode())
                    info = apply_turn(e, record, k)
                    e['turns'].append(dict(turn=len(e['turns']) + 1, sample_id=q['sample_id'], response_status=res.get('response_status'),
                                           output_tokens=res.get('output_tokens'), **info))
                    event(directory, 'SAVED', run_id=run_id, sample_id=q['sample_id'], repeat=0)
                write_json(eps_dir / f"{e['base_case_id']}.json", e)
        rounds += 1
    scores = [score_episode(e) for e in episodes.values() if e['status'] not in ('ACTIVE', 'UNKNOWN')]
    write_json(directory / 'episodes-summary.json', dict(run_id=run_id, condition=condition, finished=len(scores), total=len(episodes),
                                                       unknown=sum(e['status'] == 'UNKNOWN' for e in episodes.values()),
                                                       active=sum(e['status'] == 'ACTIVE' for e in episodes.values()), episodes=scores))
    return dict(status='COMPLETE' if len(scores) == len(episodes) else 'INCOMPLETE', run_id=run_id, finished=len(scores), total=len(episodes))
