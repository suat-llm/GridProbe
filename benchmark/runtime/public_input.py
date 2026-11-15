"""Construct messages from exactly the public protocol, never private indices."""
from .common import ROOT,PROTOCOL,relative_file,read_json,valid_protocol
PUBLIC={'sample_id','protocol_id','task','base_case_id','condition','prompt','images','max_new_tokens'}
CONDITION={'name','modality','skin','line','ruler','assistance'}
def validate(q):
 if set(q)!=PUBLIC or set(q['condition'])!=CONDITION:raise ValueError('PUBLIC_FIELDS')
 if not valid_protocol(q['task'],q['protocol_id']):raise ValueError('PUBLIC_PROTOCOL')
 if q['task'] not in ('E0','E12','E3','E4','E5'):raise ValueError('PUBLIC_TASK')
 if not isinstance(q['prompt'],str) or not q['prompt']:raise ValueError('PUBLIC_PROMPT')
 if len(q['images'])!=(1 if q['condition']['modality']=='image' else 0):raise ValueError('PUBLIC_IMAGES')
 instruct=4096 if q['condition']['name'].endswith('_budget4096') else 1024
 if q['max_new_tokens']!={'instruct':instruct,'thinking':32768 if q['task']=='E0' else 16384}:raise ValueError('PUBLIC_BUDGET')
 for name in q['images']:relative_file(ROOT/'data/public',name)
 return q
def messages(q,image_values=None):
 validate(q)
 images=image_values if image_values is not None else [str(relative_file(ROOT/'data/public',x)) for x in q['images']]
 if len(images)!=len(q['images']):raise ValueError('IMAGE_COUNT')
 return [{'role':'user','content':[{'type':'image','image':v} for v in images]+[{'type':'text','text':q['prompt']}]}]
def guard_real(q,scope,execute):
 if not execute or scope.get('runtime_enabled') is not True:raise ValueError('REAL_DISABLED')
 if q['task']!='E12' or scope.get('allowed_tasks')!=['E12']:raise ValueError('TASK_NOT_ALLOWED')
 validate(q)
 if not scope.get('offline_passed') or not scope.get('preflight_passed') or not scope.get('deployment_verified'):raise ValueError('REAL_GATES_INCOMPLETE')
 return True
