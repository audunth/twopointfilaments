import math

import numpy as np
import scipy.optimize as sco

from twopointfilaments import constants, TwoPoint
from twopointfilaments.farsol import far_sol_geometry, far_sol_profiles
from twopointfilaments.farsol_numerical import FarSOL
from twopointfilaments.exceptions import ModelSolutionError

__all__ = ['TBTPW']

# Absolute tolerance for the nuF root. nuF can be small (~1e-3), so the absolute tolerance must be well below
# brentq's default 2e-12 to keep the root error well below that of the far-SOL integration (~1e-11). 
NUF_XTOL = 1e-14



class TBTPW:
    """
    Two-Box Two-Point model with Wall fluxes.

    Two-box extention of the two-point model including near-SOL and far-SOL,
    ballooning and fluxes to the walls.

    Input parameters:
        coll: Reference collisionality
        what: Perpendicular to parallel transport time
        RF: Far-SOL target recycling factor
        gamma: Sheath heat coeffificient
        tau: Ion to electron temperature ratio. 
        ion_species: Default to deuterium.
        doL: normalized parallel ballooning length.
        lhat: far-SOL width divided by near-SOL width.
        perturbed: If True, the far-SOL temperature is given by the Pade closure,
            otherwise the far-SOL energy equation is integrated numerically.

    If a run fails, the reason is given as a ModelSolutionError with a negative error code.
    Single-digit error codes are for unacceptable solutions, such as too hot far-SOL or failing near-SOL heat dissipation.
    Double digit errors are numerical issues such as failing convergence for root finding or failing integration.
    """
    def __init__(self, coll, what, 
                 RF=0.01, doL=0.2, lhat=5,
                 gamma=7,tau=1,ion_species='deuterium',
                 perturbed = True):
        self.coll = coll
        self.xi = constants.xi_factor(tau,ion_species)*coll
        self.what = what
        self.RF = RF
        self.ghat = gamma/(1+tau)
        self.doL = doL
        self.lhat = lhat
        self.perturbed = perturbed
        self.status = np.nan
        self.message = ''

        self.ndN=np.nan
        self.TuN=np.nan
        self.TdN=np.nan

        self.nuF=np.nan
        self.ndF=np.nan
        self.TuF=np.nan
        self.TdF=np.nan


        if what>0:
            try:
                self._calculate_near_sol()
                self._calculate_far_sol(perturbed)
                self.status = 0
            except ModelSolutionError as e:
                self.message = e.message
                self.status = e.status

        else:
            TP = TwoPoint(coll, gamma, tau, ion_species)
            self.nuN = 1
            self.ndN = TP.ndN
            self.TuN = TP.TuN
            self.TdN = TP.TdN
            self.status = 0

    def _calculate_near_sol(self):
        # The three near-SOL equations combined give for the upstream temperature:
        def find_TuN():
            '''
            Uses mpmath to find the root of the polynomial P for t=T_uN^0.5. 

            The model only has an acceptable solution if t<tmax=b**(-0.5), otherwise there is a thermal transport catastrophe. 
            This in particular requires P(tmax)>0 so the polynomial changes sign in 0<t<tmax.
            The variables a, b, c are collections of model parameters as defined below.
            '''
            # Define constants
            a = (2/(self.ghat*self.xi))**7
            d = 2.5*self.what*(1+self.lhat)*self.doL*self.xi 
            e0 = 1-np.exp(-1/self.doL)
            e1 = 1-self.doL*e0
            b = d*e0
            c = d*e1
            
            P = lambda t:t**21-a*(1-b*t**2)**7+c*t**16-t**14
            if not P(b**(-0.5))>0:
                raise ModelSolutionError('Near-SOL sheath dissipation is non-positive.', -1)
            try:
                res = sco.brentq(P,0,b**(-0.5))
                return res**2
            except ValueError:
                raise ModelSolutionError('TuN root not numerically verified', -10) from None

        self.TuN = find_TuN()
        self.TdN = (2*(1-2.5*self.what*(1+self.lhat)*self.doL*self.xi*self.TuN*(1-np.exp(-1/self.doL)))/(self.ghat*self.xi*self.TuN))**(2) 
        self.ndN = 0.5*self.TuN/self.TdN
        self.nuN = 1.

    # The far-SOL target family: for given nuF, the target relations give TdF, ndF and chi.

    def _g1(self):
        return -self.what*self.doL*(1+1./self.lhat)*math.expm1(-1./self.doL)

    # For a value of nuF, the two following equations combined with the momentum equation give tuF.
    def _tdf(self, nuf):
        g1 = self._g1()
        return (((25*g1**2+10*self.ghat*(1-self.RF)*self.TuN/(1-nuf))**0.5-5*g1) / (2*self.ghat))**2

    def _ndf(self, nuf):
        return self._g1()*(1-nuf)/((1-self.RF)*self._tdf(nuf)**0.5)

    def _chi(self, nuf):
        '''
        The dimensionless parameter in the heat equation which sets the profile of theta(x) = T(x)/TdF.
        Will be used to optimize the far-SOL integrated momentum equation.
        With ndF inserted, chi = 0.5*xi*g1*(1-nuF)*TdF^(-5/2). Since g1 > 0 and TdF increases strictly with nuF,
        chi decreases strictly with nuF, from chi(0) = 0.5*xi*g1*TdF(0)^(-5/2) to 0 as nuF -> 1,
        where TdF -> 10*ghat*(1-RF)*TuN/(4*ghat**2*(1-nuF)) and chi ~ (1-nuF)^(7/2).
        '''
        return 0.5*(1-self.RF)*self.xi*self._ndf(nuf)*self._tdf(nuf)**(-2)

    def _set_far_sol(self, nuf, theta, mach):
        self.nuF = nuf
        self.TdF = self._tdf(nuf)
        self.ndF = self._ndf(nuf)
        self.TuF = 2*self.ndF*self.TdF/self.nuF
        self.theta = theta
        self.mach = mach

        if not 0<self.nuF<=1:
            raise ModelSolutionError('unacceptable far-SOL density', -3)
        if not 0<self.TuF<=self.TuN:
            raise ModelSolutionError('unacceptable far-SOL temperature', -4)

    def _far_sol_pade_root(self):
        '''nuF with the Pade closure for theta(0).'''
        geom = far_sol_geometry(self.RF, self.doL, self.ghat)

        def theta0(nuf):
            chi = self._chi(nuf)
            return 1+4*geom.u1[0]**2*chi/(2*geom.u1[0]+(5*geom.u1[0]**2+2*geom.v[0])*chi)

        # Taking the equation above together with the ndf-solution, we get
        # from the momentum equation
        def fitfun(nuf):
            return 0.5*theta0(nuf)*nuf/self._ndf(nuf)-1

        # fitfun(0) = -1 and fitfun -> +inf as nuf -> 1.
        try:
            return sco.brentq(fitfun,0,1-1e-12,xtol=NUF_XTOL)
        except ValueError:
            raise ModelSolutionError('nuF solver did not converge', -11) from None

    def _far_sol_perturb(self):
        res = self._far_sol_pade_root()

        # The far-SOL is only subsonic if cond = (1-R_F)*h(x)*\sqrt{\theta(x)} \leq 1.
        # This is checked inside far_sol_profiles.
        theta, mach = far_sol_profiles(self._chi(res), self.RF, self.doL, self.ghat)
        self._set_far_sol(res, theta, mach)

    def _far_sol_exact(self):
        nuf_max = 1-1e-12

        # A member of the family is choked (no subsonic far SOL) if chi(nuf) is too large. chi decreases with
        # nuf, so the choked members lie below the admissible ones. They are given fitfun = -1, which keeps the
        # sign structure: fitfun < 0 below the root and fitfun -> +inf as nuf -> 1.
        # Each evaluated member is kept (FarSOL, or None if choked), so the root needs no new integration.
        members = {}
        values = {0.: -1.}    # fitfun(0) = -1 for any theta(0), no integration needed
        def fitfun(nuf):
            if nuf not in values:
                try:
                    fs = FarSOL(self._chi(nuf), self.RF, self.doL, self.ghat)
                except ModelSolutionError as e:
                    # e.status=-2 indicates a choked solution, which should have values[nuf]=-1.
                    if e.status != -2:
                        raise
                    fs = None
                members[nuf] = fs
                values[nuf] = -1. if fs is None else 0.5*fs.theta0*nuf/self._ndf(nuf)-1
            return values[nuf]

        # Start the bracket search from the Pade root, which is usually close to the exact root.
        try:
            nuf_start = self._far_sol_pade_root()
        except ModelSolutionError:
            nuf_start = 0.5
        nuf_low, nuf_high = _bracket_nuf(fitfun, nuf_start, nuf_max)

        res = sco.brentq(fitfun,nuf_low,nuf_high,xtol=NUF_XTOL)
        fitfun(res)    # Make sure res is in members, values.

        # brentq keeps a sign change between two evaluated members. If its negative end is a choked member, the
        # sign change is the jump at the choke boundary, fitfun > 0 for all admissible members, and there is no
        # subsonic solution. (nuf = 0 is never the end of a converged bracket, since fitfun ~ -1 near nuf = 0.)
        nuf_pos = min(nuf for nuf, f in values.items() if f > 0)
        nuf_neg = max(nuf for nuf, f in values.items() if f <= 0 and nuf < nuf_pos)
        if members.get(nuf_neg) is None or members.get(res) is None:
            raise ModelSolutionError('far-SOL is not subsonic', -2)

        fs = members[res]
        self._set_far_sol(res, fs.theta, fs.mach)

    def _calculate_far_sol(self, perturbed=True):
        if perturbed:
            return self._far_sol_perturb()
        else:
            return self._far_sol_exact()


def _bracket_nuf(fitfun, nuf_start, nuf_max):
    """
    Bracket the nuF root of the exact solver, starting from nuf_start and stepping geometrically in 1 - nuf.

    fitfun must be negative below the root, with fitfun(0) < 0, and positive above it, up to nuf_max < 1.
    Stepping in 1 - nuf avoids the members near nuf = 0, where chi is huge (up to ~1e9) and the integration
    is stiff. If fitfun(nuf_start) > 0, the lower end steps down by doubling 1 - nuf until fitfun <= 0, which
    happens at nuf = 0 at the latest; otherwise the upper end steps up by halving 1 - nuf until fitfun > 0.

    Returns (nuf_low, nuf_high) with fitfun(nuf_low) <= 0 < fitfun(nuf_high).
    Raises ModelSolutionError with status -11 if fitfun is still <= 0 at nuf_max.
    """
    nuf_low = nuf_high = nuf_start
    if fitfun(nuf_low) > 0:
        while fitfun(nuf_low) > 0:
            nuf_high = nuf_low
            nuf_low = max(1-2*(1-nuf_low), 0.)
    else:
        while fitfun(nuf_high) <= 0:
            if nuf_high == nuf_max:
                raise ModelSolutionError('nuF solver did not converge', -11)
            nuf_low = nuf_high
            nuf_high = min(1-0.5*(1-nuf_high), nuf_max)
    return nuf_low, nuf_high


