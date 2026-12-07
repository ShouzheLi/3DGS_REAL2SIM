"""Compare the hand-coded splat gradients to centered finite differences away from cutoffs."""
import numpy as np
from raster import pass_image
s=np.array([[4.31,4.27,3.8,.12,3.5,.62,.7,.2,.3],[4.6,4.4,4.,-.27,3.7,.45,.2,.6,.8]])
ids=np.arange(2)
dummy=np.zeros((1,1,3))
def draw(params):
    return pass_image(params,ids,8,8,dummy,dummy,False)[0]
up=np.random.default_rng(128).normal(size=(8,8,3))
_,analytic=pass_image(s,ids,8,8,draw(s),up,True)
numeric=np.zeros_like(s)
for index in np.ndindex(s.shape):
    d=np.zeros_like(s)
    d[index]=1e-5
    numeric[index]=np.sum((draw(s+d)-draw(s-d))*up)/(2e-5)
np.testing.assert_allclose(analytic,numeric,rtol=1e-5,atol=1e-7)
print('maximum gradient discrepancy',np.abs(analytic-numeric).max())
