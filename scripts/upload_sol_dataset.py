"""Upload only the validated private Sol reconstruction dataset and verify Hub hashes."""
from pathlib import Path
import hashlib,json,os,sys
if '--standard' in sys.argv:os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
from huggingface_hub import HfApi,CommitOperationAdd
from huggingface_hub.errors import RepositoryNotFoundError
R=Path(__file__).resolve().parent.parent;P=R/'hf-upload-datikz-codex-sol-2200-001';REPO='Uruva/DaTikZ-from-Codex-6.1-Sol';STATE=R/'hf-upload-datikz-codex-sol-2200-001-upload-state.json';RECEIPT=R/'hf-upload-datikz-codex-sol-2200-001-receipt.json'
def main():
 summary=json.loads((P/'metadata/validation.json').read_text());files=json.loads((P/'metadata/files.json').read_text());assert summary['repo_id']==REPO and summary['records']==2200 and summary['visibility']=='private'
 for f in files:
  p=P/f['path'];assert p.is_file()and p.stat().st_size==f['size']and hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']
 from huggingface_hub.utils import logging as hub_logging
 hub_logging.set_verbosity_info()
 import faulthandler
 faulthandler.dump_traceback_later(180,repeat=True)
 api=HfApi();assert api.whoami()['name']=='Uruva'
 try:
  info=api.dataset_info(REPO)
  assert STATE.exists(),'Existing repository is not recorded as created by this uploader; refusing to overwrite'
  state=json.loads(STATE.read_text());assert state['repo_id']==REPO and state['source_export_sha256']==summary['source_export_sha256']
  assert info.private,'Refusing to upload to a public dataset'
 except RepositoryNotFoundError:
  api.create_repo(REPO,repo_type='dataset',private=True,exist_ok=False)
  STATE.write_text(json.dumps(dict(repo_id=REPO,source_export_sha256=summary['source_export_sha256']),indent=2)+'\n')
 assert api.dataset_info(REPO).private
 # Few small commits preserve resumability while binary data is sent through LFS/Xet.
 for label,patterns in [('Training images and description-TikZ pairs',['.gitattributes','data/**']),('Compiled reconstruction PDFs',['pdfs/**']),('Visual comparison sheets',['review/**']),('Dataset card and validation metadata',['README.md','metadata/**'])]:
  if '--metadata-only' in sys.argv and label!='Dataset card and validation metadata':continue
  print('Uploading:',label,flush=True)
  selected=[p for p in sorted(P.rglob('*'))if p.is_file()and any(p.relative_to(P).as_posix()==v or (v.endswith('/**')and p.relative_to(P).as_posix().startswith(v[:-2]))for v in patterns)]
  for offset in range(0,len(selected),20):
   chunk=selected[offset:offset+20];ops=[]
   for path in chunk:
    op=CommitOperationAdd(path_in_repo=path.relative_to(P).as_posix(),path_or_fileobj=path);op.upload_info.sha256=hashlib.sha256(path.read_bytes()).digest();api.preupload_lfs_files(repo_id=REPO,repo_type='dataset',additions=[op],num_threads=1,free_memory=False);ops.append(op);faulthandler.cancel_dump_traceback_later();faulthandler.dump_traceback_later(180,repeat=True);print(f'Transferred {op.path_in_repo}',flush=True)
   api.create_commit(repo_id=REPO,repo_type='dataset',operations=ops,num_threads=1,commit_message=f'{label}: files {offset+1}-{offset+len(chunk)}');print(f'Committed {label}: {min(offset+20,len(selected))}/{len(selected)} files',flush=True)
 info=api.dataset_info(REPO,files_metadata=True);assert info.private
 remote={f.rfilename:f for f in info.siblings};expected={f['path']:f for f in files}
 # files.json is deliberately excluded from its own hash manifest.
 manifest=P/'metadata/files.json';expected['metadata/files.json']=dict(size=manifest.stat().st_size,sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
 for name,f in expected.items():
  assert name in remote,name;rf=remote[name];assert rf.size==f['size'],(name,rf.size,f['size'])
  if rf.lfs:
   v=rf.lfs;digest=v.sha256 if hasattr(v,'sha256')else v['sha256'];assert digest==f['sha256'],name
  else:
   buf=(P/name).read_bytes();assert rf.blob_id==hashlib.sha1(b'blob '+str(len(buf)).encode()+b'\0'+buf).hexdigest(),name
 extras=set(remote)-set(expected);assert not extras,extras
 receipt=dict(repo_id=REPO,url=f'https://huggingface.co/datasets/{REPO}',revision=info.sha,private=info.private,records=2200,remote_files_verified=len(expected),source_export_sha256=summary['source_export_sha256'],verification='Every uploaded file size and LFS SHA256 or Git blob hash matched the staged payload.')
 RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n');faulthandler.cancel_dump_traceback_later();print(json.dumps(receipt,indent=2),flush=True)
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,default=R,help='Workspace containing the validated upload payload');parser.add_argument('--standard',action='store_true',help='Use standard HTTP/LFS transfer instead of Xet');parser.add_argument('--metadata-only',action='store_true',help='Publish corrected card/metadata and verify the full remote dataset');args=parser.parse_args();R=args.workspace.resolve();P=R/'hf-upload-datikz-codex-sol-2200-001';STATE=R/'hf-upload-datikz-codex-sol-2200-001-upload-state.json';RECEIPT=R/'hf-upload-datikz-codex-sol-2200-001-receipt.json';main()
