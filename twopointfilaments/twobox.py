import math

import numpy as np
import scipy.optimize as sco

from twopointfilaments import constants, TwoPoint
from twopointfilaments.farsol import far_sol_geometry, far_sol_profiles
from twopointfilaments.exceptions import ModelSolutionError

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
            
            Pdt14 = lambda t:t**21-a*(1-b*t**2)**7+c*t**16-t**14
            if not Pdt14(b**(-0.5))>0:
                raise ModelSolutionError('Near-SOL sheath dissipation is non-positive.', -1)
            try:
                res = sco.brentq(Pdt14,0,b**(-0.5))
                return res**2
            except ValueError:
                raise ModelSolutionError('Root not numerically verified', -10) from None

        self.TuN = find_TuN()
        self.TdN = (2*(1-2.5*self.what*(1+self.lhat)*self.doL*self.xi*self.TuN*(1-np.exp(-1/self.doL)))/(self.ghat*self.xi*self.TuN))**(2) 
        self.ndN = 0.5*self.TuN/self.TdN
        self.nuN = 1.

    def _far_sol_perturb(self):
        g1 = -self.what*self.doL*(1+1./self.lhat)*math.expm1(-1./self.doL)
        geom = far_sol_geometry(self.RF, self.doL, self.ghat)
        
        # The two following equations combined with the momentum equation give tuf, given nuf.
        def tdf_sqrt(nuf):
            return ((25*g1**2+10*self.ghat*(1-self.RF)*self.TuN/(1-nuf))**0.5-5*g1) / (2*self.ghat)
        def ndf(nuf):
            return g1*(1-nuf)/((1-self.RF)*tdf_sqrt(nuf))

        # From the integral of the heat equation, we have another way, tuf = \theta*ndf
        def chi(nuf):
            return 0.5*(1-self.RF)*self.xi*ndf(nuf)*tdf_sqrt(nuf)**(-4)
        
        def theta0(nuf):
            return 1+4*geom.u1[0]**2*chi(nuf)/(2*geom.u1[0]+(5*geom.u1[0]**2+2*geom.v[0])*chi(nuf))

        # Putting these together gives
        def fitfun(nuf):
            return 0.5*theta0(nuf)*nuf/ndf(nuf)-1

        # fitfun(0) = -1 and fitfun -> +inf as nuf -> 1.
        try:
            res = sco.brentq(fitfun,0,1-1e-12)
        except ValueError:
            raise ModelSolutionError('nuF solver did not converge', -11) from None
        
        # The far-SOL is only subsonic if cond = (1-R_F)*h(x)*\sqrt{\theta(x)} \leq 1. 
        # This is checked inside far_sol_profiles.
        theta, mach = far_sol_profiles(chi(res), self.RF, self.doL, self.ghat)

        self.nuF = res
        self.TdF = tdf_sqrt(res)**2
        self.ndF = ndf(res)
        self.TuF = 2*self.ndF*self.TdF/self.nuF
        self.theta = theta
        self.mach = mach

        if not 0<self.nuF<=1:
            raise ModelSolutionError('unacceptable far-SOL density', -3)
        if not 0<self.TuF<=self.TuN:
            raise ModelSolutionError('unacceptable far-SOL temperature', -4)


    
    def _calculate_far_sol(self, perturbed=True):
        if perturbed:
            return self._far_sol_perturb()
        else:
            raise NotImplementedError
