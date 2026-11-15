# ms-swift external plugin: E3 rewards scored with the benchmark's official scorer (code-v11 runtime.schemas.score).
# Registered as three ORMs so each component is logged separately; total reward = 0.25*e3_start + 0.5*e3_type + 0.25*e3_end
# via --reward_funcs e3_start e3_type e3_end --reward_weights 0.25 0.5 0.25. Invalid / unparseable JSON -> 0 for all three.
import json, sys
CODE = '/path/to/gridprobe-workdir/code-v11'
for p in (CODE, CODE + '/shared'):
    if p not in sys.path: sys.path.insert(0, p)
from runtime.schemas import score  # noqa: E402
from swift.rewards import ORM, orms  # noqa: E402


def _scores(completions, solution, e3_action, **kw):
    out = []
    for c, s, a in zip(completions, solution, e3_action):
        truth = json.loads(s) if isinstance(s, str) else s
        try:
            r = score('E3', truth, {'action': a}, {'raw': c if isinstance(c, str) else str(c)})
            out.append((0, 0, 0) if r.get('invalid') and r.get('parse_error') else (r['start'], r['type'], r['end']))
        except Exception:
            out.append((0, 0, 0))
    return out


class E3Start(ORM):
    def __call__(self, completions, **kwargs):
        return [float(x[0]) for x in _scores(completions, **kwargs)]


class E3Type(ORM):
    def __call__(self, completions, **kwargs):
        return [float(x[1]) for x in _scores(completions, **kwargs)]


class E3End(ORM):
    def __call__(self, completions, **kwargs):
        return [float(x[2]) for x in _scores(completions, **kwargs)]


orms['e3_start'] = E3Start
orms['e3_type'] = E3Type
orms['e3_end'] = E3End
