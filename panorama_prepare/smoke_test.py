"""Synthetic-only checks. Not evidence for the student's report experiments."""
import numpy as np
import cv2
from panorama import *

rng=np.random.default_rng(42)
# A known non-degenerate transform and 20% outliers.
p=rng.uniform(10,180,(50,2)); H0=np.array([[1.01,.02,15],[-.01,.99,8],[.0001,-.0002,1.]])
q=project(H0,p);m=np.column_stack([p,q]);m[-10:,2:]=rng.uniform(0,200,(10,2))
H,mask,stats=ransac(m,100,1,42); assert mask.sum()==40 and errors(H,m[:40]).max()<1e-7
# Verify a chain maps frame 2 to frame 0.
A=np.array([[1,0,-15],[0,1,0],[0,0,1.]])
C=chain([A,A],0);assert np.allclose(project(C[-1],np.array([[0.,0.]])),[[30,0]])
# Verify inverse identity reconstruction and blend endpoints.
im=rng.integers(0,256,(100,140,3),dtype=np.uint8);w,mask=warp(im,np.eye(3),im.shape[:2]);assert mask.all() and np.array_equal(w,im)
# A repeatable, textured synthetic scene; use only to test feature/warp plumbing.
scene=np.zeros((260,400,3),np.uint8)
for i in range(250):
    x,y=rng.integers([10,10],[390,250]);color=tuple(int(v) for v in rng.integers(60,255,3));cv2.circle(scene,(int(x),int(y)),int(rng.integers(2,11)),color,-1)
a=scene[:,:300];b=scene[:,40:340]
for det in ['harris','sift']:
    f=features(a,det,(),500);g=features(b,det,(),500);m=match(f,g);H,mask,s=ransac(m,100,3,42); err=errors(H,np.array([[100,100,60,100],[150,150,110,150]],float));assert max(err)<3,(det,err);print(det,'features:',len(f[0]),'matches:',len(m),'inliers:',mask.sum(),'check_error:',err.tolist())
    stitched,mask=stitch([a,b],chain([H],0));assert stitched.shape[1]>=330
print('PASS: DLT, RANSAC, chaining, inverse warp, Harris and DoG/SIFT synthetic stitching.')
