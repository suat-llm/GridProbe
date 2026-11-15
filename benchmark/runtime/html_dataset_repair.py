"""Build a separate HTML-v0.6 dataset revision without touching active evidence."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import shutil
from unittest.mock import patch

from . import dataset
from .independent_validation import rows_to_state, verify_replay, wall_family

SOURCE_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'sokostate-html-v06-1'
LENGTHS = (5, 10, 15, 20)
BLOCKED = ('wall', 'box_wall', 'box_box')


def read_lines(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def e0_compliant(board):
    return 2 * board['k'] <= board['p_star'] <= 20


def quota_ok(h, n_blocked, n_push, level):
    """Exact original E4/build_items.py quota semantics, including level-2 cap."""
    if level == 1:
        if h <= 5:
            return n_blocked >= 1 and n_push >= 1
        return .1 * h <= n_blocked <= .3 * h and .1 * h <= n_push <= .3 * h
    if level == 2:
        return n_blocked >= 1 and n_push >= 1 and n_blocked <= .3 * h + 1
    return n_blocked + n_push >= 1


def sequence_seed(board_id, h):
    material = f'{PROTOCOL}|20261019|E4|{board_id}|{h}'
    return int.from_bytes(hashlib.sha256(material.encode('utf-8')).digest()[:8], 'big')


def make_sequence(rows, h, seed, tries=20000):
    """Independent uniform UDLR proposal stream followed by original rejection quotas."""
    level = dataset.Level(rows)
    rng = random.Random(seed)
    attempts = {}
    for quota_level in (1, 2, 3):
        limit = tries if quota_level == 1 else tries // 4
        for attempt in range(limit):
            player, boxes = level.player, level.boxes
            actions, types = [], []
            for _ in range(h):
                action = rng.choice('UDLR')
                types.append(dataset.step_type(level, player, boxes, action))
                player, boxes, _ = level.step(player, boxes, action)
                actions.append(action)
            nb, np = sum(t in BLOCKED for t in types), types.count('push')
            if quota_ok(h, nb, np, quota_level):
                attempts[str(quota_level)] = attempt + 1
                actions = ''.join(actions)
                trace = verify_replay(rows, actions)
                initial = rows_to_state(rows)[1]
                return dict(h=h, actions=actions, types=types, quota_level=quota_level,
                            n_blocked=nb, n_push=np, sequence_seed=seed,
                            sequence_seed_rule='SHA256(protocol|20261019|E4|board_id|h) first8 big-endian',
                            attempts_by_level=attempts,
                            trajectory=[initial['player']] + [s['player'] for s in trace],
                            boxes_trajectory=[initial['boxes']] + [s['boxes'] for s in trace])
        attempts[str(quota_level)] = limit
    return None


def require_draft_path(source_root, draft_root):
    source_root, draft_root = Path(source_root).resolve(), Path(draft_root).resolve()
    if draft_root == source_root or not draft_root.is_relative_to(source_root / 'revisions'):
        raise ValueError('DRAFT_PATH must be a separate child of source revisions/')
    return draft_root


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _emit(task, boards, cases, draft):
    with patch.object(dataset, 'ROOT', draft), patch.object(dataset, 'PROTOCOL', PROTOCOL):
        result = dataset.emit(task, boards, cases)
    # Use the unchanged original template even if active emit has a legacy cap addition.
    if task == 'E0':
        public = read_lines(draft / 'data/public/E0.jsonl')
        index = {i['sample_id']: i for i in read_lines(draft / 'data/private/E0-index.jsonl')}
        for p in public:
            i, c = index[p['sample_id']], p['condition']
            p['prompt'] = dataset.prompt_e0(c['modality'],
                                          legend=dataset.legend_for(c['skin']) if c['skin'] else None,
                                          text=dataset.to_text(i['rows']))
        dataset.write_lines(draft / 'data/public/E0.jsonl', public)
    return result


def _repair_e0(source, draft):
    originals = read_lines(source / 'data/private/boards/E0.jsonl')
    path = draft / 'data/private/boards/E0-repair-checkpoint.json'
    checkpoint = dataset.read(path) or {'accepted': {}, 'attempts': {}, 'failures': []}
    accepted, attempts = checkpoint['accepted'], checkpoint['attempts']
    seen = {b['layout_hash'] for b in originals if e0_compliant(b)}
    seen.update(b['layout_hash'] for b in accepted.values())
    failures = []
    for b in originals:
        old_id = b['board_id']
        if e0_compliant(b) or old_id in accepted:
            continue
        n, k = b['n'], b['k']
        slot = b['generation']['slot']
        history = attempts.setdefault(old_id, [])
        for attempt in range(len(history), 300):
            seed = dataset.derived_seed(20261015, 'E0', n, k, 1, slot, attempt)
            rng = random.Random(seed)
            density = rng.choice([0., .1] if n == 6 else [.1, .2])
            record = dict(base_seed=20261015, task='E0', size=n, box_count=k,
                          bank_attempt=1, slot=slot, attempt=attempt, seed=seed,
                          quadrant_target=None, reverse_generation_node_limit=150000,
                          forward_verification_node_limit=400000, wall_ratio=density,
                          minimum_push_bound_axis='box_count', minimum_push_bound=2*k)
            candidate = dataset.generate_by_pushes(n, k, density, 2*k, 20, rng, node_limit=150000)
            reason = 'NO_REVERSE_CANDIDATE'
            if candidate is not None:
                rows, _ = candidate
                layout = dataset.layout_hash(rows)
                if layout in seen:
                    reason = 'EXACT_WALL_LAYOUT_DUPLICATE'
                else:
                    try:
                        minimum, reference = dataset.Level(rows).solve(limit=400000)
                    except dataset.SolverLimit:
                        reason = 'UNKNOWN_FORWARD_LIMIT'
                    else:
                        if minimum is None or not 2*k <= minimum <= 20:
                            reason = 'FORWARD_PUSH_RANGE'
                        else:
                            verify_replay(rows, reference, True)
                            static, initial = rows_to_state(rows)
                            accepted[old_id] = dict(b, rows=rows, static=static, initial=initial,
                                                   p_star=minimum, reference=reference,
                                                   moves=len(reference), cap=3*len(reference),
                                                   wall_ratio=density, quadrant=dataset.quadrant(rows),
                                                   layout_hash=layout, wall_family_id=wall_family(rows),
                                                   generation=record, solvability='SOLVABLE',
                                                   source='html_v06_replacement_reverse_push',
                                                   reference_independently_verified=True)
                            seen.add(layout)
                            reason = 'ACCEPTED'
            history.append(dict(record, result=reason))
            if reason == 'ACCEPTED':
                print(f'E0 replacement {old_id}: {minimum} pushes, attempt {attempt + 1}', flush=True)
                break
            # Retain bounded rejection evidence and support interruption recovery.
            if len(history) % 10 == 0:
                dataset.save(path, checkpoint)
        if old_id not in accepted:
            failures.append(dict(board_id=old_id, n=n, k=k, attempts=len(history),
                                 reason='CANDIDATE_LIMIT_300'))
        checkpoint['failures'] = failures
        dataset.save(path, checkpoint)
    if failures:
        return dict(state='INCOMPLETE_DATA', failures=failures,
                    replacements_complete=len(accepted), replacements_required=52)
    boards, mapping = [], []
    for ordinal, old in enumerate(originals, 1):
        board = deepcopy(accepted.get(old['board_id'], old))
        new_id = f'HTML06E0B{ordinal:04d}'
        board.update(board_id=new_id, previous_board_id=old['board_id'],
                     reused_board_rows=old['board_id'] not in accepted)
        boards.append(board)
        mapping.append(dict(previous_board_id=old['board_id'], board_id=new_id,
                            state_changed=old['board_id'] in accepted,
                            old_p_star=old['p_star'], new_p_star=board['p_star']))
    expected = Counter({(n, k): 25 for n in (6, 8, 10) for k in (1, 2, 3)})
    if Counter((b['n'], b['k']) for b in boards) != expected or not all(e0_compliant(b) for b in boards):
        raise AssertionError('E0_HTML_QUOTAS')
    result = _emit('E0', boards, [(b, b['board_id']+'C01', {}, {'actions':b['reference']}) for b in boards], draft)
    result.update(reused_boards=len(boards)-len(accepted), replaced_boards=len(accepted), mapping=mapping)
    return result


def _repair_e4(source, draft):
    source_boards = read_lines(source / 'data/private/boards/E4.jsonl')
    checkpoint_path = draft / 'data/private/boards/E4-repair-checkpoint.json'
    checkpoint = dataset.read(checkpoint_path) or {'sequences': {}, 'failures': []}
    sequences = checkpoint['sequences']
    boards, cases, missing = [], [], []
    for original in source_boards:
        board = {k: deepcopy(v) for k, v in original.items() if not k.startswith('root_')}
        board['action_generation'] = 'independent_uniform_UDLR_proposals_rejection_sampled'
        boards.append(board)
        for h in LENGTHS:
            key = f"{board['board_id']}|{h}"
            if key not in sequences:
                got = make_sequence(board['rows'], h, sequence_seed(board['board_id'], h))
                if got is None:
                    missing.append(dict(board_id=board['board_id'], h=h,
                                        seed=sequence_seed(board['board_id'], h),
                                        attempts_by_level={'1':20000,'2':5000,'3':5000},
                                        reason='ALL_QUOTA_LEVELS_EXHAUSTED'))
                else:
                    sequences[key] = got
            if key in sequences:
                extra = dict(sequences[key], seq_id=f"HTML06{board['board_id']}H{h:02d}",
                             previous_board_id=board['board_id'])
                cases.append((board, extra['seq_id'], extra, {'trajectory':extra['trajectory']}))
        checkpoint['failures'] = missing
        dataset.save(checkpoint_path, checkpoint)
        print(f'E4 {board["board_id"]}: {len(cases)}/480 independent sequences', flush=True)
    if missing:
        return dict(state='INCOMPLETE_DATA', boards=len(boards), cases=len(cases), missing=missing)
    result = _emit('E4', boards, cases, draft)
    result.update(quota_levels={str(k):v for k,v in sorted(Counter(c[2]['quota_level'] for c in cases).items())},
                  quota_levels_by_length={str(h):dict(Counter(c[2]['quota_level'] for c in cases if c[2]['h']==h)) for h in LENGTHS},
                  action_generation='independent_uniform_UDLR_proposals_rejection_sampled',
                  stored_root_metadata=False)
    return result


def build_draft(source_root=SOURCE_ROOT, draft_root=None):
    source = Path(source_root).resolve()
    draft = require_draft_path(source, draft_root or source/'revisions/html-v06-draft')
    draft.mkdir(parents=True, exist_ok=True)
    protected = [p for base in ('data/public', 'data/private', 'runs/formal', 'runs/compat')
                 for p in (source/base).rglob('*') if p.is_file()]
    protected += [source/'manifests/input-freeze.json']
    before = {str(p.relative_to(source)): _sha(p) for p in protected}
    inventory = dict(status='DRAFT_BUILDING_NOT_ACTIVATED', protocol_id=PROTOCOL,
                     source_protocol_id=dataset.PROTOCOL, runtime_enabled=False,
                     source_freeze_sha256=_sha(source/'manifests/input-freeze.json'),
                     source_root=str(source), draft_root=str(draft), tasks={})
    report_path = draft/'reports/offline/html-data-repair.json'
    dataset.save(report_path, inventory)
    # E12/E3 retain original IDs, prompts, state, answers, image bytes and protocol.
    for task in ('E12', 'E3'):
        rels = [f'data/public/{task}.jsonl', f'data/private/{task}-index.jsonl',
                f'data/private/{task}-answers.jsonl', f'data/private/boards/{task}.jsonl']
        public = read_lines(source/rels[0])
        rels += ['data/public/'+image for p in public for image in p['images']]
        for rel in rels:
            target = draft/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or _sha(target) != _sha(source/rel):
                shutil.copyfile(source/rel, target)
        inventory['tasks'][task] = dict(state='UNCHANGED_COPY', inputs=len(public),
                                       protocol_id=dataset.PROTOCOL, byte_identical_files=len(rels))
    inventory['tasks']['E4'] = _repair_e4(source, draft)
    dataset.save(report_path, inventory)
    inventory['tasks']['E0'] = _repair_e0(source, draft)
    changed = [rel for rel, digest in before.items() if not (source/rel).exists() or _sha(source/rel) != digest]
    inventory['protected_source_files'] = len(before)
    inventory['protected_source_changed'] = changed
    if changed:
        inventory['status'] = 'SOURCE_CHANGED_DURING_BUILD'
    elif any(t['state']=='INCOMPLETE_DATA' for t in inventory['tasks'].values()):
        inventory['status'] = 'INCOMPLETE_DATA_NOT_ACTIVATED'
    else:
        inventory['status'] = 'DRAFT_COMPLETE_NOT_ACTIVATED'
        files = sorted(p for base in ('data/public','data/private')
                       for p in (draft/base).rglob('*') if p.is_file() and 'checkpoint' not in p.name)
        frozen = {str(p.relative_to(draft)):_sha(p) for p in files}
        identity = hashlib.sha256(json.dumps(frozen,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        inventory['draft_input_digest'] = identity
        inventory['formal_unique_inputs'] = sum(len(read_lines(draft/f'data/public/{t}.jsonl')) for t in ('E0','E12','E3','E4'))
        inventory['new_task_protocol_ids'] = {'E0':PROTOCOL,'E4':PROTOCOL,'E12':dataset.PROTOCOL,'E3':dataset.PROTOCOL}
        dataset.save(draft/'manifests/input-freeze-draft.json',
                     dict(protocol_id=PROTOCOL, status='DRAFT_NOT_ACTIVATED', runtime_enabled=False,
                          input_digest=identity, files=frozen, ancestry=inventory['source_freeze_sha256']))
    dataset.save(report_path, inventory)
    return inventory
