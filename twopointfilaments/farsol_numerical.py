"""
Far-SOL profiles given chi, solved numerically.
"""

import functools

import numpy as np
from scipy.integrate import solve_ivp

from twopointfilaments.exceptions import ModelSolutionError

__all__ = ['FarSOL']

class FarSOL:
    def __init__(self, chi, RF, doL, ghat, tol=1e-12):
        self.x = np.linspace(0,1,200)
        self.h = lambda x: np.expm1(-x/doL)/np.expm1(-1/doL)
        self.Msq = lambda x, theta: (1-np.sqrt(1-(1-RF)**2*self.h(x)**2*theta))/(1+np.sqrt(1-(1-RF)**2*self.h(x)**2*theta))
        
        def theta_rhs(x,theta):
            return 2*chi*self.h(x)*(theta*(5+self.Msq(x,theta))-2*ghat/(1-RF))/(7*theta**2.5)
        
        _sol = solve_ivp(theta_rhs, (1.,0.), [1.], method='DOP853', rtol=tol, atol=tol, t_eval = self.x[::-1])

        if not _sol.success:
            raise ModelSolutionError(f'Model integration failed: {_sol.message}', -13)
        
        # Save result, flip theta vector
        self.theta = _sol.y[0,::-1]

        cond = (1-RF)*self.h(self.x)*self.theta**0.5
        # Written as 'not ... <= 1' so that NaN in cond also counts as a failure.
        if not np.max(cond)<=1:
            raise ModelSolutionError('far-SOL is not subsonic', -2)

        self.mach = cond/(1+np.sqrt(1-cond**2))
