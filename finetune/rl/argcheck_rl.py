import sys, os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from swift.arguments import RLHFArguments, SftArguments
from swift.utils import parse_args
cls = RLHFArguments if sys.argv[1] == 'rlhf' else SftArguments
args, rest = parse_args(cls, sys.argv[2:])
print('unparsed:', rest)
for k in ('rlhf_type','reward_funcs','reward_weights','num_generations','temperature','beta','max_completion_length','per_device_train_batch_size',
          'gradient_accumulation_steps','steps_per_generation','generation_batch_size','max_steps','freeze_vit','freeze_aligner','modules_to_save',
          'target_regex','learning_rate','save_steps','use_vllm','external_plugins','num_train_epochs'):
    print(k, '=', str(getattr(args, k, '?'))[:150])
