"""Independent rotation cross-check only; not part of the NumPy panorama pipeline.
Requires numpy and opencv-python. Uses the official every-5 extracted Set 1 frames.
Run from the repository root: python verify_camera_rotation.py
Or use the Colab backup ZIP: python verify_camera_rotation.py --zip panorama_COMPLETE.zip
"""
import argparse, json, csv, zipfile
from pathlib import Path
import cv2
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames',default='final_data/every5_official')
    parser.add_argument('--zip',default=None)
    parser.add_argument('--out',default='rotation_crosscheck.json')
    args=parser.parse_args()
    cv2.setNumThreads(2)
    archive=zipfile.ZipFile(args.zip) if args.zip else None
    def read_file(name):
        return archive.read(args.frames.rstrip('/')+'/'+name) if archive else (Path(args.frames)/name).read_bytes()
    meta=json.loads(read_file('summary.json'))
    index={item['src_frame']:item['file'] for item in meta['saved']}
    start,end=min(index),max(index)
    steps=(15,30,60)
    selections={step:sorted(set(range(start,end+1,step))|{end}) for step in steps}
    required=sorted(set().union(*selections.values()))
    if not all(i in index for i in required):
        raise ValueError('The official every-5 frame sequence is required.')
    detector=cv2.SIFT_create(nfeatures=2200)
    features={}
    for i in required:
        im=cv2.imdecode(np.frombuffer(read_file(index[i]),np.uint8),cv2.IMREAD_GRAYSCALE)
        h,w=im.shape
        k,d=detector.detectAndCompute(im,None)
        features[i]=(np.float64([x.pt for x in k]),d)
    hfov=70.0
    f=w/2/np.tan(np.deg2rad(hfov/2))
    center=np.array([(w-1)/2,(h-1)/2])
    matcher=cv2.BFMatcher()
    def rays(x):
        y=np.column_stack(((x-center)/f,np.ones(len(x))))
        return y/np.linalg.norm(y,axis=1)[:,None]
    def estimate(i,j):
        a,da=features[i]; b,db=features[j]
        m=[x for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for x,y in [pair] if x.distance<.75*y.distance]
        p=np.array([a[x.queryIdx] for x in m]);q=np.array([b[x.trainIdx] for x in m])
        if len(p)<4: raise ValueError(f'Insufficient matches for {i}-{j}')
        _,mask=cv2.findHomography(p,q,cv2.RANSAC,3.0)
        if mask is None: raise ValueError(f'No robust homography for {i}-{j}')
        keep=mask.ravel().astype(bool)
        a,b=rays(p[keep]),rays(q[keep]); weights=np.ones(len(a))
        for _ in range(8):
            U,_,V=np.linalg.svd((b*weights[:,None]).T@a)
            R=U@np.diag([1,1,np.linalg.det(U@V)])@V
            e=np.linalg.norm(a@R.T-b,axis=1)
            weights=np.minimum(1,.003/np.maximum(e,1e-10))
        return R,int(keep.sum()),float(np.median(e)*f)
    results=[]
    for step,inds in selections.items():
        total=np.eye(3); counts=[]; residuals=[]
        for i,j in zip(inds,inds[1:]):
            R,n,e=estimate(i,j); total=R@total; counts.append(n); residuals.append(e)
        yaw=abs(np.degrees(np.arctan2(total[0,2],total[2,2])))
        angle=np.degrees(np.arccos(np.clip((np.trace(total)-1)/2,-1,1)))
        results.append(dict(interval=step,pairs=len(counts),yaw_deg=float(yaw),rotation_angle_deg=float(angle),min_homography_inliers=min(counts),median_ray_residual_px_equivalent=float(np.median(residuals))))
    data=dict(method='Independent SIFT / RANSAC homography inlier selection / robust SO(3) fit on normalized camera rays; cross-check only',assumptions=dict(horizontal_fov_deg=hfov,square_pixels=True,principal_point='image center',pure_rotation_approximation=True),start_frame=start,end_frame=end,frame_size=[w,h],opencv_version=cv2.__version__,results=results,limitations='Not a physical sensor measurement. Translation, camera calibration error, lens distortion and stabilization can bias this estimate. Does not replace original extract_frames.py summary.')
    Path(args.out).write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(json.dumps(data,indent=2))
    if archive:archive.close()

if __name__=='__main__': main()
