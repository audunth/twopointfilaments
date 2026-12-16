"""
Far-SOL geometry for the Padé closure. Computes u_1(0) and v(0) given R_F, doL and ghat.

Usage:
    geom = far_sol_geometry(RF, doL, ghat)   # cached: built once per (RF, doL, ghat)
    u_1 = geom.u1_0
    v = geom.v_0
"""

import functools

import numpy as np
from scipy.integrate import solve_ivp

from twopointfilaments.exceptions import ModelSolutionError

__all__ = ['FarSOLGeometry', 'far_sol_geometry', 'far_sol_profiles']

class FarSOLGeometry:
    def __init__(self, RF, doL, ghat, tol=1e-12):
        self.doL = doL
        self.RF = RF
        self.ghat = ghat
        self.h = lambda x: np.expm1(-x/doL)/np.expm1(-1/doL)
        # For small doL, h(x) ~ 1 near 1, so we compute 1-h exactly
        self.one_minus_h = lambda x: np.exp(-x/doL)*np.expm1(-(1-x)/doL)/np.expm1(-1/doL)
        # S = sqrt(1-(1-RF)^2 h^2), rewritten to avoid 1-h - cancellation.
        self.S = lambda x: np.sqrt((RF + (1-RF)*self.one_minus_h(x))*(1 + (1-RF)*self.h(x)))
        self.M0sq = lambda x: (1-self.S(x))/(1+self.S(x))

        def duvdx(x,Y):
            # Y = [u1, v]
            du1 = -self.h(x) * (2*ghat/(1-RF) - 5 - self.M0sq(x)) / 7
            # dv/dx = 0 for RF = 0 at the target, where u_1 = 0 and u_1/S -> 0
            if (RF==0)&(x==1):
                dv = 0
            else:
                dv = -(2/7) * self.h(x) * Y[0] * (4 + 1./self.S(x))
            return [du1, dv]
        
        # Use x_eval to get OK sampling of the profiles
        x_eval = np.linspace(1,0,200)
        self._sol = solve_ivp(duvdx, (1.,0.), [0.,0.], method='DOP853', rtol = tol, atol=tol, t_eval = x_eval)
        if not self._sol.success:
            raise ModelSolutionError(f'u_1, v integration failed: {self._sol.message}', -12)
        
        # Save results, flip vectors
        self.x = x_eval[::-1]
        self.u1, self.v = self._sol.y[:, ::-1]

# Cache FarSOLGeometry, so it is computed only once for each set of parameters
# functools.cache requires exact match for arguments, hence the wrapper.

@functools.cache
def _cached(RF, doL, ghat):
    return FarSOLGeometry(RF, doL, ghat)

def far_sol_geometry(RF=0.0, doL=0.2, ghat=3.5):
    return _cached(float(RF), float(doL), float(ghat))

def far_sol_profiles(chi, RF=0.0, doL=0.2, ghat=3.5):
    geom = far_sol_geometry(RF, doL, ghat)

    theta = np.ones_like(geom.x)
    theta[:-1] = 1+4*geom.u1[:-1]**2*chi/(2*geom.u1[:-1]+(5*geom.u1[:-1]**2+2*geom.v[:-1])*chi)

    cond = (1-RF)*geom.h(geom.x)*theta**0.5
    # Written as 'not ... <= 1' so that NaN in cond also counts as a failure.
    if not np.max(cond)<=1:
        raise ModelSolutionError('far-SOL is not subsonic', -2)

    M = cond/(1+np.sqrt(1-cond**2))

    return theta, M
