"""
Make figures of all variables
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib as mpl
import cosmoplots
from twopointfilaments import TBTPW, xi_factor
plt.style.use(["cosmoplots.default"])

dataloc = '/home/ath019/Projects/twopointfilaments/twopointfilaments/data/'
saveloc='/home/ath019/Projects/twopointfilaments/twopointfilaments/figures/'

SCAN_FIELDS = ['P', 'ndN', 'TuN', 'TdN', 'nuF', 'ndF', 'TuF', 'TdF']

def load_scan(perturbed, RF_val):
    """
    Load TBTPW_scan_p{perturbed}.npz and select the RF closest to RF_val.
    The scan fields are returned with the RF axis removed, i.e. with shape (coll, what, lhat, doL).
    """
    D = np.load(dataloc+f'TBTPW_scan_p{perturbed}.npz')
    rf_ind = np.argmin(np.abs(D['RF']-RF_val))
    out = {name: D[name] for name in ['coll', 'what', 'lhat', 'doL']}
    out['RF'] = D['RF'][rf_ind]
    for name in SCAN_FIELDS:
        out[name] = np.take(D[name], rf_ind, axis=4)
    return out

def make_figure(data, coll, what, doL, lhat, dname, log=True, suffix=''):
    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
    for li in range(len(lhat)):
        for dj in range(len(doL)):
            ind = li + len(lhat)*dj
            plot = ax[ind].contourf(X, Y, np.log10(data[:,:,li,dj]), cmap='cividis')#, vmin=0,vmax=10, levels = 10)
            fig.colorbar(plot, ax=ax[ind])
            ax[ind].text(1., 2, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'})
            if li == 0:
                ax[ind].set_ylabel(r'$\log_{10} \hat{\omega}$')
            if dj == len(doL)-1:
                ax[ind].set_xlabel(r'$\log_{10} \nu_{\mathrm{ref}}$')
    fig.savefig(saveloc+dname+'vs_coll_what'+suffix+'.eps')

def plot_vars(perturbed=True, RF_val=0.01):
    D = load_scan(perturbed, RF_val)
    suffix = f"_RF{D['RF']:.3f}"
    coll, what = np.meshgrid(D['coll'], D['what'],indexing='ij')
    what = np.stack((np.stack((what,)*D['lhat'].size,axis=-1),)*D['doL'].size,axis=-1)
    coll = np.stack((np.stack((coll,)*D['lhat'].size,axis=-1),)*D['doL'].size,axis=-1)
    for dname in ['ndN', 'TuN', 'TdN', 'nuF', 'ndF', 'TuF', 'TdF']:
        make_figure(D[dname], D['coll'], D['what'], D['doL'], D['lhat'], dname+'_', log=True, suffix=suffix)

    for data, dname in zip([1./D['TuN']**2, D['ndN']/D['TdN']**2, D['nuF']/D['TuF']**2, D['ndF']/D['TdF']**2],
                           ['uN','dN','uF','dF']):
        make_figure(data*coll, D['coll'], D['what'], D['doL'], D['lhat'], 'coll_'+dname+'_', log=True, suffix=suffix)

    
    make_figure(what/D['TuN']**0.5, D['coll'], D['what'], D['doL'], D['lhat'], 'what_uN_', log=True, suffix=suffix)
    make_figure(what/D['TuF']**0.5, D['coll'], D['what'], D['doL'], D['lhat'], 'what_uF_', log=True, suffix=suffix)
    make_figure(D['TuF']/D['TuN'], D['coll'], D['what'], D['doL'], D['lhat'], 'TuFvTuN_', log=True, suffix=suffix)

def plot_good(perturbed=True, RF_val=0.01):
    D = load_scan(perturbed, RF_val)
    data = D['P']
    print(np.min(data))
    coll = D['coll']
    what = D['what']
    doL = D['doL']
    lhat = D['lhat']

    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
    for li in range(len(lhat)):
        for dj in range(len(doL)):
            ind = li + len(lhat)*dj
            plot = ax[ind].pcolor(X, Y, data[:,:,li,dj], cmap='cividis', vmin=-2,vmax=0)
            fig.colorbar(plot, ax=ax[ind])
            ax[ind].text(1., 2, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'})
            if li == 0:
                ax[ind].set_ylabel(r'$\log_{10} \hat{\omega}$')
            if dj == len(doL)-1:
                ax[ind].set_xlabel(r'$\log_{10} \nu_{\mathrm{ref}}$')
            #ax[ind].set_xlim(-1,2)
            #ax[ind].set_ylim([-2,2])
    fig.savefig(saveloc+f"good_params_p_{perturbed}_RF{D['RF']:.3f}.eps")

def compare_exact_perturbed(RF_val=0.01):
    DTrue = load_scan(True, RF_val)
    DFalse = load_scan(False, RF_val)
    data = DTrue['TuF']/DFalse['TuF']
    data = np.abs(data-1)
    coll = DTrue['coll']
    what = DTrue['what']
    doL = DTrue['doL']
    lhat = DTrue['lhat']

    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
    for li in range(len(lhat)):
        for dj in range(len(doL)):
            ind = li + len(lhat)*dj
            plot = ax[ind].pcolor(X, Y, data[:,:,li,dj], cmap='cividis')
            fig.colorbar(plot, ax=ax[ind])
            ax[ind].text(1., 2, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'})
            if li == 0:
                ax[ind].set_ylabel(r'$\log_{10} \hat{\omega}$')
            if dj == len(doL)-1:
                ax[ind].set_xlabel(r'$\log_{10} \nu_{\mathrm{ref}}$')
            #ax[ind].set_xlim(-1,2)
            #ax[ind].set_ylim([-2,2])
    fig.savefig(saveloc+f"TuF_perturbed_v_exact_RF{DTrue['RF']:.3f}.eps")

def compare_near_standard(what_ind, perturbed=True, RF_val=0.01):
    D = load_scan(perturbed, RF_val)
    coll = D['coll']
    what = D['what']
    doL = D['doL']
    lhat = D['lhat']

    TP = np.load(dataloc+'TwoPoint.npz')

    fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
    for li in range(len(lhat)):
        for dj in range(len(doL)):
            ind = li + len(lhat)*dj
            ax[ind].plot(np.log10(coll), D['ndN'][:,what_ind,li,dj]/TP['ndN'], label=r'$n_{d,N}$')
            ax[ind].plot(np.log10(coll), D['TuN'][:,what_ind,li,dj]/TP['TuN'], label=r'$T_{u,N}$')
            ax[ind].plot(np.log10(coll), D['TdN'][:,what_ind,li,dj]/TP['TdN'], label=r'$T_{d,N}$')
            ax[ind].text(1., 2, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'})
            ax[ind].set_xlabel(r'$\log_{10} \nu_{\mathrm{ref}}$')
    fig.savefig(saveloc+f"tp_vs_what{what[what_ind]:.4f}_RF{D['RF']:.3f}.eps")

def test_vs_ofar_coll(perturbed=True, RF_val=0.01):
    D = load_scan(perturbed, RF_val)
    coll = D['coll']
    what = D['what']
    doL = D['doL']
    lhat = D['lhat']

    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    fig, ax = cosmoplots.figure_multiple_rows_columns(len(doL),len(lhat))
    for li in range(len(lhat)):
        for dj in range(len(doL)):
            ind = li + len(lhat)*dj
            ofar = 10**(Y)/D['TuF'][:,:,li,dj]**0.5
            #colluF = 10**(X)*D['nuF'][:,:,li,dj]/D['TuF'][:,:,li,dj]**2
            #plot = ax[ind].scatter(np.log10(colluF), np.log10(ofar), color = mpl.colormaps['cividis'](300))
            plot = ax[ind].pcolor(X, np.log10(ofar), Y, cmap = 'cividis')
            ax[ind].axhline(np.log10(0.1), c='k')
            ax[ind].axhline(np.log10(1.), c='grey')
            ax[ind].plot(np.log10(coll), -0.3-0.5*np.log10(coll))
            fig.colorbar(plot, ax=ax[ind])
            ax[ind].text(0.62, 0.1, rf'$\hat{{\lambda}}={lhat[li]},\, \hat{{\delta}}={doL[dj]}$', bbox={'facecolor':'white'}, transform=ax[ind].transAxes)
            #ax[ind].set_xlim(-1,2)
            #ax[ind].set_ylim([-2,2])
            ax[ind].set_ylabel(r'$\log_{10} \hat{\omega}/\sqrt{T_\mathrm{u,F}}$')
            ax[ind].set_xlabel(r'$\log_{10} \nu_{\mathrm{ref}}$')
                #ax[ind].plot(np.log10(colluN), -0.33*np.log10(colluN), 'k')
            #if dj == len(doL)-2:
            #ax[ind].plot(np.log10(coll),0.0 -0.66*np.log10(coll), 'r')

    fig.savefig(saveloc+f"ofar_coll_ref_RF{D['RF']:.3f}.eps")

def make_fig_ofar(perturbed=True, RF_val=0.01):
    D = load_scan(perturbed, RF_val)
    coll = D['coll']
    what = D['what']
    doL = D['doL']
    lhat = D['lhat']

    X, Y = np.meshgrid(np.log10(coll), np.log10(what), indexing='ij')
    
    figN,axN = plt.subplots()
    figF,axF = plt.subplots()
    figP,axP = plt.subplots()
    figC,axC = plt.subplots()
    for li in range(1,len(lhat)-2):
        for dj in range(2,len(doL)-1):
            ofar = 10**(Y)/D['TuF'][:,:,li,dj]**0.5
            #colluN = 10**(X)/D['TuN'][:,:,li,dj]**2

            #good = (ofar>0.95)&(ofar<1.05)
            good = (ofar>0.45)&(ofar<0.55)
            
            ndN = D['ndN'][:,:,li,dj][good]
            TuN = D['TuN'][:,:,li,dj][good]
            TdN = D['TdN'][:,:,li,dj][good]
            nuF = D['nuF'][:,:,li,dj][good]
            ndF = D['ndF'][:,:,li,dj][good]
            TuF = D['TuF'][:,:,li,dj][good]
            TdF = D['TdF'][:,:,li,dj][good]

            axN.scatter(10**X[good], np.log10(ndN), label='ndN/nuN')
            axN.scatter(10**X[good], np.log10(TuN), label='TuN/Tref')
            axN.scatter(10**X[good], np.log10(TdN/TuN), label='TdN/TuN')

            axF.scatter(10**X[good], np.log10(ndF/nuF), label='ndF/nuF')
            axF.scatter(10**X[good], np.log10(TdF/TuF), label='TdF/TuF')

            axP.scatter(10**X[good], np.log10(TuN), label='u,N')
            axP.scatter(10**X[good], np.log10(nuF*TuF), label='u, F')

            axC.scatter(10**X[good], np.log10(1./TuN**2), label='uN')
            axC.scatter(10**X[good], np.log10(ndN/TdN**2), label='dN')
            axC.scatter(10**X[good], np.log10(nuF/TuF**2), label='uF')
            axC.scatter(10**X[good], np.log10(ndF/TdF**2), label='dF')

    figN.legend()
    figF.legend()
    figP.legend()
    figC.legend()

    figN.savefig(saveloc+f"nearsol_ofar{0.5}_lhat{lhat[li]}_doL{doL[dj]}_RF{D['RF']:.3f}.eps")
    figF.savefig(saveloc+f"farsol_ofar{0.5}_lhat{lhat[li]}_doL{doL[dj]}_RF{D['RF']:.3f}.eps")
    figP.savefig(saveloc+f"pressure_ofar{0.5}_lhat{lhat[li]}_doL{doL[dj]}_RF{D['RF']:.3f}.eps")
    figC.savefig(saveloc+f"coll_ofar{0.5}_lhat{lhat[li]}_doL{doL[dj]}_RF{D['RF']:.3f}.eps")


if __name__=="__main__":
    #test2()
    #test_vs_ofar_coll()
    #make_fig_ofar()
    RF_vals = [0, 0.01, 0.05]
    for RF in RF_vals:
        compare_exact_perturbed(RF)
        #plot_good(False, RF)
        #plot_good(True, RF)
        #plot_vars(False, RF)
        #compare_near_standard(0, RF_val=RF)
        #compare_near_standard(20, RF_val=RF)
