"""CPU-only: parse the exact train.sh argument list with swift's own parser (no model weights). Usage: argcheck.py ARGS..."""
import sys, os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from swift.arguments import SftArguments
from swift.utils import parse_args
args, rest = parse_args(SftArguments, sys.argv[1:])
print('unparsed:', rest)
for k in ('model_type', 'template', 'tuner_type', 'target_modules', 'modules_to_save', 'freeze_vit', 'freeze_aligner', 'max_pixels', 'max_length',
          'per_device_train_batch_size', 'gradient_accumulation_steps', 'learning_rate', 'num_train_epochs', 'save_steps', 'save_total_limit', 'deepspeed',
          'attn_impl', 'output_dir', 'lora_rank', 'lora_alpha', 'lora_dropout', 'warmup_ratio', 'lr_scheduler_type'):
    v = getattr(args, k, '?'); print(k, '=', (str(v)[:200]))
