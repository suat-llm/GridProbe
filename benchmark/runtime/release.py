"""Versioned input freezes and immutable ancestry for user-authorized corrections."""
from .common import ROOT,read_json,sha

def active_freeze(root=ROOT):
 pointer=root/'manifests/active-input-freeze.json'
 name=read_json(pointer)['manifest'] if pointer.exists() else 'manifests/input-freeze.json'
 path=root/name
 if pointer.exists() and sha(path)!=read_json(pointer)['sha256']:raise ValueError('ACTIVE_FREEZE_HASH')
 return path

def preserved_source_file(name,digest,root=ROOT):
 """An old input may only move to its recorded archive, never disappear."""
 path=root/name
 if path.is_file() and sha(path)==digest:return path
 receipt=root/'manifests/html-data-revision.json'
 if receipt.exists():
  rel=read_json(receipt).get('previous_files',{}).get(name)
  if rel:
   path=root/rel
   if path.is_file() and sha(path)==digest:return path
 raise ValueError('ORIGINAL_INPUT_NOT_PRESERVED:'+name)
