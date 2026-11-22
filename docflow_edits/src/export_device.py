from pathlib import Path
import json,hashlib,subprocess,sys,shutil,time,zipfile
here=Path(__file__).resolve().parent;top=here.parent;source=here/'device_evidence.zip'
for step in range(400):
    if source.is_file():
        try:
            with zipfile.ZipFile(source) as f:
                if f.testzip() is None:break
        except (OSError,zipfile.BadZipFile):pass
    time.sleep(8)
else:raise RuntimeError('Device evidence pending')
rel=Path('deliverables')/here.name/'device_evidence.zip';dest=top/rel;dest.parent.mkdir(exist_ok=True)
if dest.exists():assert hashlib.sha256(dest.read_bytes()).digest()==hashlib.sha256(source.read_bytes()).digest()
else:shutil.copyfile(source,dest)
folder=here/'transfer';folder.mkdir(exist_ok=True)
def export(*args):
    return json.loads(subprocess.check_output([sys.executable,str(top/'tools/export_evidence_file.py'),str(rel),*map(str,args)]))
meta=export();size=6000
for offset in range(0,meta['bytes'],size):
    item=export(offset,min(size,meta['bytes']-offset));(folder/f'{offset:09d}.json').write_text(json.dumps(item),encoding='ascii')
(folder/'manifest.json').write_text(json.dumps(dict(meta,chunk=size)),encoding='ascii')
print('READY',meta,flush=True)
