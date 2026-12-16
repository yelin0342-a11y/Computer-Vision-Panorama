"""Check exported statistics, geometry and interpolation. Run from repository root."""
from pathlib import Path
import sys, json, csv, math
sys.path.insert(0,'panorama_prepare')
import numpy as np
import cv2
from panorama import *

root=Path('results_final')
def data(exp):
    rows=json.loads((root/exp/'stats.json').read_text())
    with (root/exp/'stats.csv').open(encoding='utf-8-sig') as f:
        exported=list(csv.DictReader(f))
    assert len(exported)==len(rows)
    for a,b in zip(rows,exported):
        assert all(str(v)==b[k] for k,v in a.items())
    return rows

for exp in ['E1a','E1b']:
    r=data(exp)
    for t in r:
        pre='proxy_' if 'proxy_correct' in t else ''
        assert abs(t[pre+'correct']/t['matches']-t[pre+'precision'])<1e-9
    if exp=='E1b':
        for start in range(0,42,6):
            g=r[start:start+6]
            print(g[0]['variant'],np.mean([t['correct'] for t in g]),100*np.mean([t['precision'] for t in g]))
for t in data('E2'):
    if 'failure' in t:
        assert t['draws']==0 and t['matches']<4
    else:
        w=t['inliers']/t['matches']
        assert w==t['inlier_ratio'] and math.ceil(math.log(.01)/math.log1p(-w**4))==t['estimated_iterations_99pct']
        assert t['best_iteration']<=t['draws']==500
cp=json.loads(Path('checkpoints.json').read_text())
imgs=[cv2.imread(str(p)) for p in sorted(Path('final_data/set1').glob('frame*.jpg'))]
fs=list(map(features,imgs))
hs=[]
for t in data('E3'):
    i=t['pair']
    m=match(fs[i],fs[i+1])
    H,k,_=ransac(m,500,3,42,t['normalized'],t['refit'])
    if t['normalized'] and t['refit']:
        hs.append(H)
    z=np.array(cp[f'{i}-{i+1}'])
    assert z.shape==(5,4)
    pred=H@np.vstack([z[:,:2].T,np.ones(5)])
    err=np.hypot(*(pred[:2]/pred[2]-z[:,2:].T))
    assert abs(err.mean()-t['mean_check_error_px'])<1e-6
    print('E3',i,t['normalized'],t['refit'],err.mean(),err.tolist())
rr=data('E4_runs')
assert len(rr)==180
for t in data('E4'):
    g=[v for v in rr if all(t[k]==v[k] for k in ['pair','iterations','tau'])]
    assert sorted(v['run'] for v in g)==list(range(10))
    a=[v['inliers'] for v in g]
    mu=sum(a)/10
    assert mu==t['mean_inliers'] and abs(sum((v-mu)**2 for v in a)/10-t['variance_inliers'])<1e-9
print('E4 180 runs / population variance OK')
assert len(data('E5'))==8
assert np.isclose(sample(np.array([[0.,2.],[4.,6.]]),np.array([.5]),np.array([.5]))[0],3)
a=np.ones((1,401,3));b=0*a
x=np.arange(401)
for t in data('E6'):
    width=t['band_px']
    expected=1*(x<=200) if width==0 else np.clip(.5+(200-x)/(400 if width=='full' else width),0,1)
    out,_=blend(a,a[:,:,0]>0,b,a[:,:,0]>0,width)
    assert np.allclose(out[0,:,0],expected)
    l=x[None,:]<=350
    r=x[None,:]>=50
    f,_=blend(a,l,b,r,width)
    rev,_=blend(b,r,a,l,width)
    assert np.allclose(f,rev)
print('E5-E6 interpolation, masks and alpha directions OK')
rows=data('E7')
pts=list(csv.DictReader(open(root/'E7_endpoint/per_point.csv')))
for t in data('E7_endpoint'):
    step=t['interval']
    g=[v for v in rows if v['interval']==step and 'pair' in v]
    assert [(v['src_first'],v['src_second']) for v in g]==[(j,j+step) for j in range(0,480,step)]
    assert np.mean([v['inliers'] for v in g])==t['mean_inliers']
    e=[math.hypot(float(v['pred_x'])-float(v['target_x']),float(v['pred_y'])-float(v['target_y'])) for v in pts if int(v['interval'])==step]
    assert len(e)==5 and np.allclose([np.mean(e),max(e)],[t['last_frame_error_px'],t['max_error_px']])
    print('E7',step,len(g),np.mean(e),max(e))
data('E7_summary')
a,b=data('E8')
for t in [a,b]:
    mats=[np.eye(3),np.linalg.inv(hs[0]),np.linalg.inv(hs[0])@np.linalg.inv(hs[1])] if t==a else [hs[0],np.eye(3),np.linalg.inv(hs[1])]
    for j in [0,2]:
        c=corners(imgs[j])
        check_domain(mats[j],imgs[j])
        u=project(mats[j],c)
        area=sum(np.linalg.det(np.array([u[k]-u[0],u[k+1]-u[0]]))/2 for k in [1,2])
        assert abs(abs(area)/(1279*719)-t[f'stretch_frame_{j}'])<1e-6
    assert t['canvas_width']*t['canvas_height']==t['canvas_area']
print('E8 reduction %',100*(1-b['canvas_area']/a['canvas_area']))
for t in data('E9'):
    H=np.array(t['H'])
    assert np.linalg.matrix_rank(H)==3
    try:
        check_domain(H,imgs[0])
        assert not t.get('warp_failure')
    except ValueError:
        assert t.get('warp_failure')=='projection pole in image'
for m in [np.array([[0,0,0,0],[1,0,1,0],[2,0,2,0],[1,1,1,1]],float),np.array([[0,0,0,0],[1,0,1,0],[0,1,0,0],[1,1,1,1]],float)]:
    try:dlt(m)
    except ValueError:continue
    raise AssertionError('accepted invalid sample')
print('E9 degenerate samples and pole rejection OK')
