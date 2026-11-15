"""data-think/: the think-tagged files written by make_sft_data_v11.py --think_tag, under the standard names
({train,val}_{image,text}[_swift].jsonl). Images are NOT copied: records keep their absolute paths into data/images.
Also checks that every think record == plain record except the answer prefix. Usage: python make_think_dir.py DATA DATA_THINK"""
import json, os, shutil, sys
src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
PFX = '<think>\n\n</think>\n\n'; n = 0
for split in ('train', 'val'):
    for mod in ('image', 'text'):
        for fmt in ('', '_swift'):
            a = os.path.join(src, f'{split}_{mod}{fmt}.jsonl'); t = os.path.join(src, f'{split}_{mod}_think{fmt}.jsonl')
            for la, lt in zip(open(a), open(t)):
                ra, rt = json.loads(la), json.loads(lt)
                assert rt['messages'][-1]['content'] == PFX + ra['messages'][-1]['content']
                rt['messages'][-1]['content'] = ra['messages'][-1]['content']; assert rt == ra; n += 1
            shutil.copyfile(t, os.path.join(dst, f'{split}_{mod}{fmt}.jsonl'))
for f in ('stats.json',): shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
open(os.path.join(dst, 'README.txt'), 'w').write('Think-tagged copy of ../data (assistant answers prefixed by "<think>\\n\\n</think>\\n\\n"); '
    'images live in ../data/images (absolute paths). Built by gen/make_think_dir.py.\n')
print('checked', n, 'record pairs')
