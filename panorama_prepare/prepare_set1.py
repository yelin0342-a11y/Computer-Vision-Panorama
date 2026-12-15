"""Run professor's extractor twice; derive regular E7 subsets from official every-5 frames."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('video'); p.add_argument('--extractor',default='/content/extract_frames.py'); p.add_argument('--data',default='/content/final_data')
a=p.parse_args(); root=Path(a.data); root.mkdir(parents=True,exist_ok=True)
for folder, extra in [('set1',[]),('every5_official',['--every','5'])]:
    subprocess.run([sys.executable,a.extractor,a.video,'--set','1','--out',str(root/folder),*extra],check=True)
base=root/'every5_official'; summary=json.loads((base/'summary.json').read_text()); records=summary['saved']; end=(int(summary['frames'])-1)//60*60
if end<60: raise SystemExit('Not enough frames for E7')
for interval in (5,15,30,60):
    folder=root/'intervals'/str(interval);folder.mkdir(parents=True,exist_ok=True)
    for f in folder.glob('frame_*.jpg'):f.unlink()
    selected=[]
    for row in records:
        src=row['src_frame']
        if src<=end and src%interval==0:
            dest=f'frame_{len(selected):03d}.jpg';shutil.copy2(base/row['file'],folder/dest);selected.append(dict(row,file=dest))
    if [r['src_frame'] for r in selected]!=list(range(0,end+1,interval)):raise ValueError('Unexpected frame selection')
    (folder/'selection.json').write_text(json.dumps({'source':'every5_official/summary.json','interval':interval,'common_last_src_frame':end,'saved':selected},indent=2))
print('Common E7 endpoint (source frame):',end)
print('Check original capture warnings in',root/'set1'/'summary.json')
