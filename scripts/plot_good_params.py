"""
Make a figure over which parameter regimes are successful
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import cosmoplots
from twopointfilaments import TBTPW
plt.style.use(["cosmoplots.default"])

saveloc='/home/ath019/Projects/twopointfilaments/twopointfilaments/figures/'

def plot_good_params(coll, what, lhat, doL, RF):

    P = np.zeros([len(coll),len(what),len(lhat),len(doL),len(RF)])

    for ci in range(len(coll)):
        print(f'{coll[ci]}',flush=True)
        for wk in range(len(what)):
            for Lj in range(len(lhat)):
                for dl in range(len(doL)):
                    for rf in range(len(RF)):
                        P[ci,wk,Lj,dl,rf]=TBTPW(coll[ci], what[wk], RF=RF[rf], lhat=lhat[Lj], doL=doL[dl]).status

    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    for rf in range(len(RF)):
        fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
        for li in range(len(lhat)):
            for dj in range(len(doL)):
                ind = li + len(lhat)*dj
                ax[ind].pcolormesh(X, Y, P[:,:,li,dj,rf], cmap='cividis', vmin=-6,vmax=0)
                ax[ind].text(1.5, 1.5, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'})
                if li == 0:
                    ax[ind].set_ylabel(r'$\log_{10} \hat{\omega}$')
                if dj == len(doL)-1:
                    ax[ind].set_xlabel(r'$\nu_{\mathrm{ref}}$')

                #ax[ind].plot(coll, (2.5*XI_FACTOR*coll*doL[dj]*(1-np.exp(-1/doL[dj]))*(1+doL[dj]-1/(1-np.exp(-1/doL[dj])))**(2/7))**(-1))
                #ax[ind].plot(coll, 7*(2.5/GHAT)**2.5/( XI_FACTOR*coll*(GHAT-3)*doL[dj]**2*(1-np.exp(-1/doL[dj]))**2*np.exp(1/doL[dj]) ))
                ax[ind].set_xlim(np.log10(coll[0]),np.log10(coll[-1]))
                ax[ind].set_ylim(np.log10(what[0]),np.log10(what[-1]))
        fig.savefig(saveloc+f'good_params_RF{RF[rf]:.3f}.eps')

if __name__=="__main__":
    coll = 10**np.linspace(-1,2,2**7)
    what = 10**np.linspace(-2,2,2**7)
    lhat = np.array([1.,2.,5.,10.])
    doL = np.array([2e-2,5e-2,1e-1,2e-1, 5e-1])
    RF = np.array([0., 0.01, 0.05])

    plot_good_params(coll, what, lhat, doL, RF)
