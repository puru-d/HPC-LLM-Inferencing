from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'data/model_manifest.json').read_text())
verified={}
for name,entry in manifest.items():
 path=root/'models'/name
 if path.stat().st_size != entry['size']:
  raise SystemExit('Incomplete: '+name)
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 assert h.hexdigest()==entry['sha256'],name
 verified[name]=dict(entry,actual_sha256=h.hexdigest())
 print('Verified',name,flush=True)
(root/'data/verified_models.json').write_text(json.dumps(verified,indent=2)+'\n')
