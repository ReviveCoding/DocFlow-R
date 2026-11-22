"""Complete paired v2 blocks in balanced order and retain superseded measurements."""
from pathlib import Path
import json,msvcrt,os,subprocess,sys,time,zipfile,hashlib
P=Path(__file__).resolve().parent;out=P/'integrated_receipts';archive=P/'superseded_wire_v1';archive.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
f=(out/'worker.lock').open('a+b')
while True:
    f.seek(0)
    try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);break
    except OSError:time.sleep(20)
os.environ['DOCFLOW_ROOT']=str(P.parent)
for b in range(10):
    order=['current','enhanced'] if b%2==0 else ['enhanced','current']
    files=[out/f'{b}-{a}.json' for a in order]
    if all(p.is_file() and read(p).get('wire_version')==2 for p in files):continue
    for p in files:
        if p.exists():p.rename(archive/p.name)
    for a in order:
        print('MEASURE',b,a,flush=True);subprocess.run([sys.executable,'-u',str(P/'windows_check.py'),str(b),a],check=True)
for _ in range(240):
    if (P/'public/blind_summary.json').is_file():break
    time.sleep(10)
z=P/'device_evidence.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as fz:
    for p in sorted(P.rglob('*')):
        if p.is_file() and (p.suffix=='.json' or p.name in ('windows_check.py','public_check.py','upgrade_wire.py','finish_windows.py','live_policy.py','ad_editor.py','names.py')):
            fz.write(p,str(p.relative_to(P)))
print('VERIFIED',len(list(out.glob('*-current.json'))),len(list(out.glob('*-enhanced.json'))),z.stat().st_size,h(z),flush=True)
