#!/usr/bin/env python3
"""Write the v0.8 (E0-plus) input freeze (input-freeze-007) and code build (code-build-scope-015) manifests and point the
active-input-freeze pointer at 004. Refuses to overwrite an existing manifest with different content."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from runtime.common import sha, fingerprint, write_json, V07_PROTOCOL

def collect(globs):
    files = {}
    for g in globs:
        for p in sorted(ROOT.glob(g)):
            if p.is_file() and '__pycache__' not in p.parts:
                files[str(p.relative_to(ROOT))] = sha(p)
    return files

inputs = collect(['data/public/*.jsonl', 'data/public/images/*.png', 'data/private/*-index.jsonl', 'data/private/*-answers.jsonl',
                  'data/v06/public/*.jsonl', 'data/v06/private/*.jsonl', 'shared/*.py', 'skins/*.py', 'skins/*.json',
                  'configs/*.json', 'runs/lists/*.json', 'scripts/build_v07.py'])
inp = dict(scope_id='sokostate-e0-e4-v10-e0plus-steps', protocol_id=V07_PROTOCOL, files=inputs, fingerprint=fingerprint(inputs),
           previous_input_freeze_sha256=sha(ROOT / 'manifests/input-freeze-006.json'),
           note='v0.10 E0-plus step-size comparison (at most 3, 5 or 7 actions per turn; text uses the current-board label): the 225 frozen v0.6 E0 levels (data/v06) and the turn prompt in shared/prompts.py; turn images are rendered at run time and hashed per request')
write_json(ROOT / 'manifests/input-freeze-007.json', inp, immutable=True)
write_json(ROOT / 'manifests/active-input-freeze.json', dict(manifest='manifests/input-freeze-007.json', sha256=sha(ROOT / 'manifests/input-freeze-007.json')))
code = collect(['bench.py', 'run_model.py', 'runtime/*.py', 'scripts/*.py', 'scripts/server/*.py', 'tests/*.py', 'shared/*.py', 'skins/*.py'])
build = dict(build_id='scope-build-015', scope_id='sokostate-e0-e4-v10-e0plus-steps', files=code, fingerprint=fingerprint(code),
             input_freeze_manifest='manifests/input-freeze-007.json', input_freeze_sha256=sha(ROOT / 'manifests/input-freeze-007.json'),
             previous_build_sha256=sha(ROOT / 'manifests/code-build-scope-014.json'),
             known_v06_scope_test_failures=['test_run_plan::test_alias_and_independent_e2_rejection', 'test_run_registry::test_workflow_surfaces_new_run_without_changing_legacy_denominators',
                                            'test_scope::test_frozen_questions_unchanged', 'test_scope::test_manifest_and_status_scope',
                                            'test_scope::test_task_registry_and_unique_counts', 'test_workflow::test_manifests_exact'])
write_json(ROOT / 'manifests/code-build-scope-015.json', build, immutable=True)
print(json.dumps(dict(inputs=len(inputs), code=len(code), input_sha=sha(ROOT / 'manifests/input-freeze-007.json'), code_sha=sha(ROOT / 'manifests/code-build-scope-015.json'))))
