"""Business sensitivity and saved-workflow topology figures; no model fitting."""
from pathlib import Path
import textwrap,zipfile,xml.etree.ElementTree as E
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
ROOT=Path(__file__).resolve().parents[2]

def create():
    out=ROOT/'outputs/report_assets/figures';out.mkdir(exist_ok=True)
    values=pd.read_csv(ROOT/'outputs/report_assets/business_assumption_sensitivity.csv')
    selected=values[(values.scope=='training_oof')&(values.nominal_capacity==.1)&(values.margin_per_retained_customer==200)]
    vmax=max(abs(selected.hypothetical_net_contribution.min()),abs(selected.hypothetical_net_contribution.max()))
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,(family,title) in zip(axes,[('logistic_regression','Logistic regression'),('random_forest','Random forest')]):
        table=selected[selected.model==family].pivot(index='assumed_causal_prevention_probability',columns='contact_cost',values='hypothetical_net_contribution').sort_index()
        image=ax.imshow(table,cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto')
        for (i,j),v in np.ndenumerate(table.to_numpy()):ax.text(j,i,f'{v:,.0f}',ha='center',va='center',fontsize=10,color='white' if abs(v)>vmax*.55 else '#17242f')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=table.columns.tolist(),yticklabels=[f'{v:.0%}' for v in table.index],xlabel='All-in contact / offer cost',ylabel='Assumed causal prevention probability',title=title)
    fig.suptitle('Hypothetical net contribution | training OOF top 10%, margin 200 units',fontsize=11)
    fig.text(.02,.01,'Scenario calculations, not measured savings. No treatment response was observed in this dataset.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.93));fig.savefig(out/'09_business_sensitivity.png',dpi=220,bbox_inches='tight');fig.savefig(out/'09_business_sensitivity.svg',bbox_inches='tight');plt.close(fig)
    # Schematic from actual saved native metanodes and connections, not an application screenshot.
    ns={'n':'http://www.knime.org/2008/09/XMLConfig'}
    for archive,name in [('Telco-Churn-Core.knwf','10_core_workflow_topology'),('Telco-Training-Diagnostics.knwf','11_diagnostic_workflow_topology')]:
        path=ROOT/'knime'/archive
        if not path.exists():continue
        with zipfile.ZipFile(path) as z:
            main=min([n for n in z.namelist() if n.endswith('/workflow.knime')],key=lambda n:n.count('/'));parent=main.rsplit('/',1)[0]
            root=E.fromstring(z.read(main));nodes={}
            for node in root.find('n:config[@key="nodes"]',ns):
                def value(k):return node.find(f'n:entry[@key="{k}"]',ns).get('value')
                identifier=value('id');child=E.fromstring(z.read(parent+'/'+value('node_settings_file')));label=child.find('n:entry[@key="name"]',ns).get('value')
                bounds=node.find('n:config[@key="ui_settings"]/n:config[@key="extrainfo.node.bounds"]',ns)
                xy={e.get('key'):int(e.get('value')) for e in bounds if e.get('key')!='array-size'}
                nodes[identifier]=(xy['0'],xy['1'],label)
            links=[]
            for c in root.find('n:config[@key="connections"]',ns):
                vals={v.get('key'):v.get('value') for v in c}
                links.append((vals.get('sourceID'),vals.get('destID')))
        fig,ax=plt.subplots(figsize=(12,7))
        for a,b in links:
            if a not in nodes or b not in nodes:continue
            x,y,_=nodes[a];xx,yy,_=nodes[b];style='arc3,rad=.06' if xx==x else 'arc3,rad=0'
            ax.add_patch(FancyArrowPatch((x+195,y+44),(xx,yy+44),arrowstyle='-|>',mutation_scale=11,lw=1,color='#8a99a7',connectionstyle=style,zorder=1))
        for x,y,label in nodes.values():
            ax.add_patch(FancyBboxPatch((x,y),195,88,boxstyle='round,pad=2,rounding_size=8',fc='#edf4f7',ec='#56829a',lw=1,zorder=2))
            clean=label.replace(' | ','\n',1);ax.text(x+97.5,y+44,'\n'.join(textwrap.fill(line,24) for line in clean.split('\n')),ha='center',va='center',fontsize=8,zorder=3)
        xx=[v[0] for v in nodes.values()];yy=[v[1] for v in nodes.values()];ax.set(xlim=(min(xx)-60,max(xx)+260),ylim=(max(yy)+170,min(yy)-100))
        ax.axis('off');ax.set_title('Saved KNIME workflow: '+('main analysis' if 'Core' in archive else 'training diagnostics'),fontsize=14,pad=12)
        fig.text(.03,.02,'Schematic generated from the actual saved native workflow topology; open metanodes in KNIME for details.',fontsize=8)
        fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    print('Business sensitivity and available workflow topology figures generated')
if __name__=='__main__':create()
