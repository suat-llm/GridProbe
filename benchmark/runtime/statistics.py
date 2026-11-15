"""Wall-family clustered row-micro bootstrap; matched cases share cluster draws."""
import math,random
from collections import defaultdict

def quantile(v,p):
 if not v:return None
 x=(len(v)-1)*p;lo=math.floor(x);hi=math.ceil(x);return v[lo]+(v[hi]-v[lo])*(x-lo)
def cluster_ci(groups,n_boot=10000,seed=20261015):
 vals=[groups[k] for k in sorted(groups) if groups[k]];n=sum(map(len,vals))
 if not n:return dict(mean=None,low=None,high=None,clusters=0,rows=0)
 sums=[sum(v) for v in vals];counts=list(map(len,vals));mean=sum(sums)/n
 # No random draw can change a constant-valued observation set.
 if all(x==vals[0][0] for v in vals for x in v):return dict(mean=mean,low=mean,high=mean,clusters=len(vals),rows=n,bootstrap_replicates=n_boot,seed=seed)
 rng=random.Random(seed);stats=[]
 for _ in range(n_boot):
  draw=[rng.randrange(len(vals)) for _ in vals];stats.append(sum(sums[j] for j in draw)/sum(counts[j] for j in draw))
 stats.sort();return dict(mean=mean,low=quantile(stats,.025),high=quantile(stats,.975),clusters=len(vals),rows=n,bootstrap_replicates=n_boot,seed=seed)
def paired(rows,coefficients,metric,n_boot=10000,expected_cases=None,cluster_field='board_id'):
 cases=defaultdict(dict)
 for r in rows:
  if r['condition'] in coefficients:
   if r['condition'] in cases[r['base_case_id']]:raise ValueError('DUPLICATE_PAIR_CONDITION')
   cases[r['base_case_id']][r['condition']]=r
 if expected_cases is not None:
  for case in expected_cases:cases.setdefault(case,{})
 groups=defaultdict(list);missing=0;matched=[]
 for case,by in sorted(cases.items()):
  if not all(c in by for c in coefficients):missing+=1;continue
  families={by[c].get(cluster_field,by[c].get('wall_family_id')) for c in coefficients}
  if len(families)!=1:raise ValueError('PAIR_FAMILY_MISMATCH')
  groups[next(iter(families))].append(sum(coefficients[c]*by[c][metric] for c in coefficients));matched.append(case)
 return dict(cluster_ci(groups,n_boot),paired_cases=len(matched),missing_cases=missing,case_ids=matched,coefficients=coefficients)
def grouped(rows,metric,field=None,cluster_field='board_id'):
 buckets=defaultdict(list)
 for r in rows:buckets[str(r.get(field,'ALL')) if field else 'ALL'].append(r)
 out={}
 for k,rs in sorted(buckets.items()):
  groups=defaultdict(list)
  for r in rs:groups[r.get(cluster_field,r.get('wall_family_id'))].append(r[metric])
  out[k]=dict(cluster_ci(groups),boards=len({r['board_id'] for r in rs}))
 return out
