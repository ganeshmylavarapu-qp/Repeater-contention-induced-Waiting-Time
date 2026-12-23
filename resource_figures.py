"""The four selected standalone paper figures, driven by live app settings.

Typography/layout match final_four_graphs/generate_paper_graphs.py.
All physical inputs are read from settings. Only plotted sweep ranges have
local controls. The schedule is fixed, not optimized over request orders.
"""
import io
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from model import paths, exposure, provisioning, single_probability

BLUE, ORANGE = '#2459a6', '#c65a16'
STYLE = {'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 'large',
         'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
         'axes.spines.top': True, 'axes.spines.right': True, 'pdf.fonttype': 42,
         'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
         'mathtext.fontset': 'dejavusans', 'xtick.direction': 'out',
         'ytick.direction': 'out', 'xtick.top': False, 'ytick.right': False,
         'xtick.minor.visible': False, 'ytick.minor.visible': False,
         'legend.frameon': True, 'legend.fancybox': True}


def label_panels(fig):
    """Label data panels in reading order; exclude colour bars and empty axes."""
    if getattr(fig, '_panel_labels_by_model', False):
        return
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.axison
            and ax.has_data() and not hasattr(ax, '_colorbar')
            and ax.get_label() != '<colorbar>']
    axes.sort(key=lambda ax: (-round(ax.get_subplotspec().get_position(fig).y1, 3),
                              ax.get_subplotspec().get_position(fig).x0))
    if len(axes) < 2:
        return
    for index, ax in enumerate(axes):
        gid = 'panel-label'
        existing = [text for text in ax.texts if text.get_gid() == gid]
        label = '(' + chr(ord('a') + index) + ')'
        if existing:
            existing[0].set_text(label)
            existing[0].set_fontsize(18)
        else:
            ax.text(0, 1.055, label, transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=18, fontweight='normal',
                    fontfamily='DejaVu Sans', clip_on=False, gid=gid)


def format_figure(fig):
    """Apply the same readable typography and borders to screen and exports."""
    from matplotlib.text import Text
    for text in fig.findobj(Text):
        text.set_fontfamily('DejaVu Sans')
        text.set_math_fontfamily('dejavusans')
        text.set_fontsize(18 if text.get_gid() == 'panel-label' else 12)
    for ax in fig.axes:
        ax.title.set_fontsize(14)
        ax.tick_params(which='both', direction='out', top=False, right=False,
                       labelsize=12)
        ax.minorticks_off()
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#222222')
            spine.set_linewidth(1.2)
    label_panels(fig)
    return fig


def resource_data(topology, minimum, maximum):
    n = np.arange(int(minimum), int(maximum)+1, dtype=np.int64)
    first = n*(n-1)**2//2
    second = n*(n-1)*(n+1)//6 if topology == 'chain' else (n-1)**2
    return pd.DataFrame({'N': n, 'Model_1_pairs': first, 'Model_2_pairs': second,
                         'Model_1_over_Model_2': first/second})


@st.cache_data(show_spinner=False, max_entries=32)
def fidelity_data(settings, delta, mode_values):
    """Same fixed priority and formula as the standalone script, live inputs."""
    n, top = int(settings['n']), settings['topology']
    routes = paths(n, top)
    counts = exposure(routes, n, top)[:, int(settings['policy'])]
    lengths = np.array([len(route)-1 for route in routes])
    swap = (settings['mem']*settings['d2'])**(2*(lengths-1))
    decay = np.exp(-(lengths*settings['t0']+counts*delta)/settings['T'])
    factor = float(np.mean(swap*decay))
    p = single_probability(settings['distance'], settings['alpha'], settings['d1'], settings['rho'])
    rows = []
    for m in mode_values:
        row = {'m': int(m)}
        for model in (1,2):
            q = provisioning(n,model,int(m),p,top)[0]
            row[f'Model_{model}_provisioning'] = q
            row[f'Model_{model}_average_fidelity'] = .5+.5*q*factor
        rows.append(row)
    return pd.DataFrame(rows)


def resource_figure(data, topology):
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
        ax = axs[0]
        ax.plot(data.N,data.Model_1_pairs,color=BLUE,lw=2.3,label='Model 1: global per-request allocation')
        ax.plot(data.N,data.Model_2_pairs,color=ORANGE,lw=2.3,label='Model 2: path-aware allocation')
        ax.set(title=f'{topology.capitalize()} network',ylabel='Total required elementary pairs',xlabel='Number of nodes, N')
        ax.legend(loc='upper left',fontsize=12)
        ax=axs[1]
        ax.plot(data.N,data.Model_1_over_Model_2,color=BLUE if topology=='chain' else ORANGE,lw=2.3,
                label=r'$3(N-1)/(N+1)$' if topology=='chain' else r'$N/2$')
        ax.set(title=f'{topology.capitalize()}: Model 1 / Model 2 Resource Ratio',xlabel='Number of nodes, N',ylabel='Required-pair ratio: Model 1 / Model 2')
        ax.legend(loc='upper left',fontsize=12)
        for ax in axs:
            ax.set_xlim(data.N.min(),data.N.max());ax.grid(alpha=.22)
            if data.N.min()==2 and data.N.max()==30:ax.set_xticks([5,10,15,20,25,30])
            else:
                ticks=np.unique(np.linspace(data.N.min(),data.N.max(),min(7,len(data))).round().astype(int));ax.set_xticks(ticks)
            for spine in ax.spines.values():
                spine.set_visible(True);spine.set_color('#222222');spine.set_linewidth(1.2)
        return fig


def fidelity_figure(data, settings):
    top=settings['topology']
    with plt.rc_context(STYLE):
        fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
        for model,color in [(1,BLUE),(2,ORANGE)]:
            ax.plot(data.m,data[f'Model_{model}_average_fidelity'],color=color,lw=2.3,label=f'Model {model}')
        ax.set(title=f'{top.capitalize()}: N = {settings["n"]}, L = {settings["distance"]:g} km',
               xlabel='Modes per physical edge, m',ylabel='Failure-inclusive average fidelity',ylim=(.49,1.01))
        width=max(1.,float(data.m.max()-data.m.min()))
        ax.set_xlim(data.m.min()-.05*width,data.m.max()+.05*width)
        if data.m.min()==0 and data.m.max()==6000:ax.set_xticks(np.arange(0,6001,1000))
        elif data.m.min()==0 and data.m.max()==160:ax.set_xticks(np.arange(0,161,20))
        ax.set_yticks(np.arange(.5,1.01,.1));ax.grid(alpha=.22)
        ax.legend(loc='upper right' if top=='chain' else 'lower right')
        return fig


def show_output(fig, data, stem, parameters):
    format_figure(fig)
    st.pyplot(fig)
    with st.expander('Parameters and data · '+stem.replace('_',' ')):
        st.json(parameters)
        st.dataframe(data,hide_index=True)
    cols=st.columns(5)
    for col,ext,mime in zip(cols[:3],['png','pdf','svg'],['image/png','application/pdf','image/svg+xml']):
        buffer=io.BytesIO();fig.savefig(buffer,format=ext,dpi=240)
        col.download_button(ext.upper(),buffer.getvalue(),stem+'.'+ext,mime,key=stem+'_'+ext)
    cols[3].download_button('CSV',data.to_csv(index=False),stem+'_data.csv','text/csv',key=stem+'_csv')
    cols[4].download_button('Parameters',json.dumps(parameters,indent=2),stem+'_parameters.json','application/json',key=stem+'_params')
    plt.close(fig)


def render(settings, delta):
    top=settings['topology']
    st.header('Resource requirements and fidelity versus modes')
    st.caption('Select Chain or Star in the sidebar. Physical values come from the sidebar, including independently entered baseline storage t₀.')
    st.subheader(top.title()+' · Pair requirements and resource ratio')
    with st.expander('Resource graph range',expanded=True):
        a,b=st.columns(2)
        low=int(a.number_input('Minimum nodes for resource graph',min_value=2,max_value=99,value=2,key=top+'_resource_min'))
        high=int(b.number_input('Maximum nodes for resource graph',min_value=3,max_value=100,value=30,key=top+'_resource_max'))
    if high<=low:
        st.error('Maximum nodes must exceed minimum nodes.')
    else:
        data=resource_data(top,low,high)
        show_output(resource_figure(data,top),data,top+'_pair_requirements',
                    {'topology':top,'node_min':low,'node_max':high,'workload':'One request per unordered pair','Model_1_colour':BLUE,'Model_2_colour':ORANGE})
    st.subheader(top.title()+' · Failure-inclusive average fidelity versus modes')
    st.caption('Uses the sidebar node count, distance, T, t₀, efficiencies and waiting interval. All pairs have fixed lexicographic request priority; this graph does not optimize the schedule. The waiting prescription follows the sidebar.')
    with st.expander('Mode sweep range',expanded=True):
        a,b,c=st.columns(3)
        low=int(a.number_input('Minimum modes for fidelity graph',min_value=0,max_value=100000,value=0,key=top+'_fixed_m_min'))
        high=int(b.number_input('Maximum modes for fidelity graph',min_value=1,max_value=100000,value=160 if top=='star' else 6000,key=top+'_fixed_m_max'))
        step=int(c.number_input('Mode increment for fidelity graph',min_value=1,max_value=100000,value=1 if top=='star' else 20,key=top+'_fixed_m_step'))
    if high<=low:
        st.error('Maximum modes must exceed minimum modes.');return
    modes=tuple(range(low,high+1,step))
    if len(modes)>2001:
        st.error('Choose a larger mode increment to keep the sweep at 2001 points or fewer.');return
    if len(modes)<2:
        st.error('Choose an increment that gives at least two mode values.');return
    with st.spinner('Calculating the fixed-order mode sweep…'):
        data=fidelity_data(settings,float(delta),modes)
    meta=dict(settings,delta_t_ms=float(delta),intrinsic_BSM_success=1,
              schedule='Fixed lexicographic unordered source-target pair priority',
              mode_min=low,mode_max=int(modes[-1]),mode_step=step,
              failure_fidelity=.5,Model_1_colour=BLUE,Model_2_colour=ORANGE)
    show_output(fidelity_figure(data,settings),data,top+'_fidelity_vs_modes',meta)
