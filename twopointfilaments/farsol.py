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

__all__ = ['FarSOLGeometry', 'far_sol_geometry']

class FarSOLGeometry:
    def __init__(self, RF, doL, ghat, tol=1e-12):
        self.doL = doL
        self.RF = RF
        self.ghat = ghat
        self.h = lambda x: np.expm1(-x/doL)/np.expm1(-1/doL)
        self.M0sq = lambda x: (1-np.sqrt(1-(1-RF)**2*self.h(x)**2))/(1+np.sqrt(1-(1-RF)**2*self.h(x)**2))

        def duvdx(x,Y):
            # Y = [u1, v]
            du1 = -self.h(x) * (2*ghat/(1-RF) - 5 - self.M0sq(x)) / 7
            # dv/dx = 0 for RF = 0 at the target, where u_1 = 0 and u_1/S -> 0
            if (RF==0)&(x==1):
                dv = 0
            else:
                dv = -(2/7) * self.h(x) * Y[0] * (4 + (1-(1-RF)**2*self.h(x)**2)**(-0.5)) 
            return [du1, dv]

        self._sol = solve_ivp(duvdx, (1.,0.), [0.,0.], method='DOP853', rtol = tol, atol=tol)
        if not self._sol.success:
            raise RuntimeError(f'u_1, v integration failed: {self._sol.message}')
        
        self.u1_0, self.v_0 = self._sol.y[:, -1]

# Cache FarSOLGeometry, so it is computed only once for each set of parameters
# functools.cache requires exact match for arguments, hence the wrapper.

@functools.cache
def _cached(RF, doL, ghat):
    return FarSOLGeometry(RF, doL, ghat)

def far_sol_geometry(RF=0.0, doL=0.2, ghat=3.5):
    return _cached(float(RF), float(doL), float(ghat))

def plot_far_sol_profiles(TBTPW):
    def f(x):
        return (1-np.exp(-x/TBTPW.doL))/(1-np.exp(-1./TBTPW.doL))
    def M2(x,T):
        # T is T(x,F)/TdF
        return (1-(1-T*f(x)**2)**0.5)/(1+(1-T*f(x)**2)**0.5)
        
    def diffq(x,T):
        c = 2*TBTPW.xi*TBTPW.ndF / (7*TBTPW.TdF**2)
        return c*T**(-2.5)*f(x) * (0.5*T*(5+M2(x,T)) - TBTPW.ghat)

    x = np.linspace(0,1,1000)[::-1]
    res=solve_ivp(diffq, [1.,0.], [1.,], t_eval=x)
    n = 2/(res.y[0,:]*(M2(x,res.y[0,:])+1))

    plt.figure()
    plt.plot(x, res.y[0,:], label='T/Td')
    plt.plot(x, np.sqrt(M2(x,res.y[0,:])), label='M')
    plt.plot(x,n,label='n/nd')
