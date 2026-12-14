"""
Far-SOL profiles given chi, solved numerically.

The far-SOL temperature theta = T/T_dF satisfies, integrated from the target (x = 1, theta = 1) to x = 0,
    d theta/dx = 2 chi h(x) [theta (5 + M^2) - 2 ghat/(1 - R_F)] / (7 theta^{5/2}),
with the subsonic Mach number M = A/(1 + sqrt(1 - A^2)), A = (1 - R_F) h(x) sqrt(theta).
A solution is admissible (subsonic) if A <= 1 everywhere.

Usage:
    fs = FarSOL(chi, RF, doL, ghat)              # profiles fs.x, fs.theta, fs.mach; raises if not subsonic
"""

import math

import numpy as np
from scipy.integrate import solve_ivp

from twopointfilaments.exceptions import ModelSolutionError

__all__ = ['FarSOL']

# The flow counts as choked if A exceeds 1 by more than CHOKE_TOL inside the bulk.
CHOKE_TOL = 1e-12

# For large chi, theta relaxes quickly to 2 ghat/((1 - R_F)(5 + M^2)) and the equation is stiff, so the
# stiff-switching LSODA is used throughout.


def _theta_ivp(chi, RF, doL, ghat, tol, t_eval=None):
    """
    Integrate theta from the target x = 1 to x = 0, stopping if the flow would have to become supersonic.
    Returns the solve_ivp result: status 0 if x = 0 was reached, 1 if the flow choked, -1 if the integration failed.
    """

    def rhs(x, y):
        theta = y[0]
        h = math.expm1(-x/doL)/math.expm1(-1/doL)
        # A^2, clipped at 1 against rounding at the sonic target for R_F = 0 and overshooting trial stages
        sq = math.sqrt(1-min((1-RF)**2*h**2*theta, 1.))
        Msq = (1-sq)/(1+sq)
        return [2*chi*h*(theta*(5+Msq)-2*ghat/(1-RF))/(7*theta**2.5)]

    def choke(x, y):
        h = math.expm1(-x/doL)/math.expm1(-1/doL)
        return 1 - (1-RF)*h*math.sqrt(max(y[0], 0.)) + CHOKE_TOL
    choke.terminal = True
    choke.direction = -1

    try:
        return solve_ivp(rhs, (1., 0.), [1.], method='LSODA', rtol=tol, atol=tol, t_eval=t_eval, events=choke)
    except ValueError as e:
        # e.g. failed location of the choke event
        raise ModelSolutionError(f'Model integration failed: {e}', -13) from None


class FarSOL:
    """
    Numerical far-SOL profiles for given chi.

    Attributes:
        x: Parallel coordinate, upstream x = 0 to target x = 1.
        theta: T(x)/T_dF.
        mach: Subsonic Mach number M(x).
        theta0: theta(0) = T_uF/T_dF.

    Raises ModelSolutionError with status -2 if the far SOL is not subsonic, -13 if the integration fails.
    """
    def __init__(self, chi, RF, doL, ghat, tol=1e-12):
        self.chi = chi
        self.x = np.linspace(0,1,200)
        self.h = lambda x: np.expm1(-x/doL)/np.expm1(-1/doL)

        # For R_F = 0 the target is sonic, and the choke event alone would admit chi slightly above chi_max.
        if RF == 0 and chi > _chi_max(doL, ghat):
            raise ModelSolutionError('far-SOL is not subsonic', -2)

        _sol = _theta_ivp(chi, RF, doL, ghat, tol, t_eval=self.x[::-1])
        if _sol.status == 1:
            raise ModelSolutionError('far-SOL is not subsonic', -2)
        if not _sol.success:
            raise ModelSolutionError(f'Model integration failed: {_sol.message}', -13)

        # Save result, flip theta vector
        self.theta = _sol.y[0,::-1]
        self.theta0 = self.theta[0]

        cond = (1-RF)*self.h(self.x)*self.theta**0.5
        # Written as 'not ... <= ...' so that NaN in cond also counts as a failure.
        if not np.max(cond)<=1+CHOKE_TOL:
            raise ModelSolutionError('far-SOL is not subsonic', -2)
        
        # A small amount of overshoot above cond = 1 is needed at RF=0. This is removed with np.minimum below.
        self.mach = cond/(1+np.sqrt(1-np.minimum(cond, 1)**2))


def _chi_max(doL, ghat):
    """
    Largest chi with a subsonic far SOL for R_F = 0, chi_max =  7/(2 (ghat - 3) doL (e^{1/doL} - 1)),
    from the slope condition at the sonic target.

    For ghat <= 3 there is no slope condition: theta does not increase upstream of the sonic target, so
    chi_max = inf, and any choking inside the far SOL is left to the choke event (no limit for R_F >= 1 - 3/ghat).
    """
    if ghat <= 3:
        return math.inf
    return 3.5/((ghat-3)*doL*math.expm1(1/doL))
