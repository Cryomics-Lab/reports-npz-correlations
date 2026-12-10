"""Calculate the report examples from the exact trajectories in the standalone explorer."""
from pathlib import Path
import json
import subprocess

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
def trajectories():
    html = (ROOT / 'explorer.html').read_text()
    script = html.split('<script>')[1].split('const errors=')[0]
    result = subprocess.check_output(['node', '-e', script + '\nconsole.log(JSON.stringify(series));'])
    return [np.array(run) for run in json.loads(result)]

def samples(run, start, span, n):
    indices = start + np.floor(np.linspace(0, span, n) + 0.5).astype(int)
    return run[indices]

def pearson(rows):
    return np.corrcoef(rows.T)[0,1]


def design_trials(pair, seed=606, trials=1000):
    """Resample days 0–56. Errors are independent across stocks, times and assays."""
    rng = np.random.default_rng(seed)
    target = pearson(pair[:561])
    result = []
    for cv in [0, .2, .6]:
        for design, visits, replicates in [('Regular', 18, 1), ('Random', 18, 1), ('Stratified', 18, 1), ('Duplicate', 9, 2)]:
            estimates = []
            for _ in range(trials):
                if design == 'Random':
                    dates = np.sort(rng.choice(561, visits, replace=False))
                elif design == 'Stratified':
                    dates = [rng.choice(block) for block in np.array_split(np.arange(561), visits)]
                else:
                    dates = np.floor(np.linspace(0, 560, visits)+.5).astype(int)
                truth = pair[dates]
                var = np.log1p(cv**2)
                measured = truth * rng.lognormal(-var/2, np.sqrt(var), (replicates, visits, 2)).mean(axis=0)
                estimates.append(pearson(measured))
            est = np.array(estimates)
            result.append(dict(cv=cv,design=design,median=np.median(est),q10=np.quantile(est,.1),
                               q90=np.quantile(est,.9),error=np.mean(abs(est-target)),edge=np.mean(abs(est)>=.5)))
    return result

def field_schedule_figure(pair):
    import matplotlib.pyplot as plt
    days = np.arange(len(pair)) / 10
    daily = np.arange(57)
    weekly = daily[::7]
    plans = [
        ('Daily station', daily),
        ('Weekly boat', weekly),
        ('Weekly, day 4 start', weekly + 4),
        ('Short cruise', np.arange(9)),
        ('Storm gap', daily[(daily < 30) | (daily > 44)]),
    ]
    fig, (stocks, visits) = plt.subplots(
        2, 1, figsize=(7.4, 4.8), sharex=True, layout='constrained',
        gridspec_kw={'height_ratios': [1.7, 1]},
    )
    for k, (name, color, marker) in enumerate([
        ('Phytoplankton', '#08766b', 'o'), ('Zooplankton', '#af4929', 's')
    ]):
        stocks.plot(days, pair[:, k], color=color, lw=1.6, label=name)
        stocks.plot(weekly, pair[weekly * 10, k], marker, color=color,
                    markeredgecolor='white', markeredgewidth=.6, markersize=5.5)
    stocks.legend(frameon=False, loc='upper left', bbox_to_anchor=(.14, 1))
    stocks.set(ylabel='Nitrogen stock (model units)', ylim=(-.35, 7.45), yticks=[0, 2, 4, 6])
    for row, (_, dates) in enumerate(plans):
        visits.plot(dates, np.full(len(dates), row), '|', markersize=10,
                    markeredgewidth=1.35, color='#20383c')
    visits.set(yticks=range(len(plans)), yticklabels=[name for name, _ in plans],
               ylim=(4.6, -.6), xlim=(-1, 61), xticks=range(0, 61, 10),
               xlabel='Model day', ylabel='Sampling plan')
    visits.tick_params(axis='y', length=0)
    visits.spines['left'].set_visible(False)
    for ax in (stocks, visits):
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#d2ddd8', lw=.6)
    return fig


def make_figures(runs, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#20383c','svg.fonttype':'none','svg.hashsalt':'cryomics'})
    folder = ROOT/'figures'
    folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(folder/name,bbox_inches='tight',facecolor='#fafbf7',metadata={'Date':None})
        plt.close(fig)
    pair = runs[2][:,:2]
    save(field_schedule_figure(pair),'field-schedules.svg')
    fig,axes = plt.subplots(1,2,figsize=(8.2,3.15),layout='constrained')
    t=np.arange(len(pair))/10
    for k,(name,color) in enumerate([('Phytoplankton','#08766b'),('Zooplankton','#af4929')]):
        axes[0].plot(t,pair[:,k],color=color,label=name)
    axes[0].legend(frameon=False,fontsize=9)
    axes[0].set(xlabel='Model day',ylabel='Nitrogen stock (model units)')
    axes[1].scatter(*pair.T,c=t,cmap='viridis',s=10,linewidths=0)
    axes[1].set(xlabel='Phytoplankton (model units)',ylabel='Zooplankton (model units)')
    fig.colorbar(axes[1].collections[0],ax=axes[1],label='Model day')
    save(fig,'bloom-and-scatter.svg')
    fig,axes=plt.subplots(1,2,figsize=(7.8,3.05),layout='constrained',sharex=True,sharey=True)
    for ax,data,title in zip(axes,[pair[::50],np.where(pair<.1,0,pair)],
                             ['A visit every five days','601 visits with a reporting floor']):
        ax.scatter(*data.T,s=23,color='#08766b',alpha=.65,linewidths=0)
        ax.set(xlabel='Phytoplankton (model units)',ylabel='Zooplankton (model units)',title=title)
    save(fig,'sampling-and-floor.svg')
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.2),layout='constrained')
    for ax,stride,tag in zip(axes,[10,40],['Every 1 time unit','Every 4 time units']):
        seq=runs[0][:121:stride]
        ax.plot(*runs[0][:121].T,color='#c4cec9',lw=1.5)
        ax.plot(*seq.T,'o',color='#08766b',ms=4)
        for a,b in zip(seq[:-1],seq[1:]):
            ax.annotate('',b,a,arrowprops={'arrowstyle':'->','color':'#08766b','lw':1.2})
        ax.set(xlim=(.38,2),ylim=(.38,2),aspect='equal',xlabel='Prey (scaled units)',ylabel='Predator (scaled units)',title=tag)
    save(fig,'phase-direction.svg')

    fig, ax = plt.subplots(figsize=(7, 3.5), layout='constrained')
    ax.axvline(pearson(pair[:561]), color='#536168', ls='--', lw=1.4, label='Full-grid correlation')
    designs = ['Regular', 'Random', 'Stratified', 'Duplicate']
    for offset, cv, color in [(-.14, .2, '#08766b'), (.14, .6, '#af4929')]:
        subset = [row for row in trials if row['cv'] == cv]
        for k, row in enumerate(subset):
            y = k + offset
            ax.plot([row['q10'], row['q90']], [y, y], color=color, lw=2)
            ax.plot(row['median'], y, 'o', color=color, label=f'{cv:.0%} noise' if k == 0 else None)
    ax.set(yticks=range(4), yticklabels=designs, ylim=(3.6, -.6), xlabel='Estimated Pearson r',
           ylabel='Sampling design')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.2), ncol=3, fontsize=9, frameon=False)
    save(fig, 'assay-uncertainty.svg')

    grazers = runs[4][:, [1, 2]]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3), layout='constrained')
    for ax, readings in zip(axes, [grazers, grazers[(grazers > .1).all(axis=1)]]):
        ranks = np.stack([rankdata(col)/len(readings) for col in readings.T])
        ax.scatter(*ranks, s=9, alpha=.55, color='#08766b', linewidths=0)
        ax.set(xlabel='Ciliate rank (fraction)', ylabel='Rotifer rank (fraction)',
               title=f'{len(readings)} visits · ρ = {spearmanr(readings).statistic:+.2f}',
               xlim=(-.04,1.04), ylim=(-.04,1.04))
    save(fig, 'grazer-ranks.svg')

    indirect = runs[3][:, [0, 2]]
    window = samples(indirect, 30, 30, 16)
    fig, ax = plt.subplots(figsize=(6.2, 3.2), layout='constrained')
    ax.scatter(*indirect.T, color='#9baead', s=11, linewidths=0, label='Full 60 days')
    ax.plot(*window.T, 'o-', markersize=4, color='#af4929', label='16 visits on days 3–6')
    ax.set(xlabel='Algal nitrogen (model units)', ylabel='Copepod nitrogen (model units)')
    ax.legend(frameon=False)
    save(fig, 'indirect-window.svg')

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.2, 4.4), layout='constrained')
    for ax, n in zip(axes, [17, 18]):
        grid = np.arange(561)
        dates = samples(grid, 0, 560, n)
        for k, label, color in [(0, 'Phytoplankton', '#08766b'), (1, 'Zooplankton', '#af4929')]:
            ax.plot(grid / 10, pair[grid,k], color=color, lw=1, alpha=.65)
            ax.plot(dates / 10, pair[dates,k], 'o', ms=4, color=color, label=label)
        ax.set(ylabel='Stock (model units)', title=f'{n} visits · r = {pearson(pair[dates]):+.3f}')
    axes[0].legend(frameon=False, ncol=2, fontsize=9, loc='upper left')
    axes[-1].set_xlabel('Model day')
    save(fig, 'extra-visit.svg')

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), layout='constrained')
    for ax, data, unit in zip(axes, [pair, 100*pair/pair.sum(axis=1,keepdims=True)],
                              ['model units', '% of joint biomass']):
        ax.scatter(*data.T, c='#08766b', s=10, alpha=.55, linewidths=0)
        ax.set(xlabel=f'Phytoplankton ({unit})', ylabel=f'Zooplankton ({unit})',
               title=f'Pearson r = {pearson(data):.3f}')
    save(fig, 'biomass-shares.svg')

    fig, ax = plt.subplots(figsize=(6.6, 3.1), layout='constrained')
    dates = np.arange(57)
    true_stock = pair[dates*10, 0]
    variance = np.log1p(.2**2)
    readings = true_stock*np.random.default_rng(606).lognormal(-variance/2, np.sqrt(variance), len(dates))
    ax.plot(t, pair[:,0], color='#08766b', lw=1.6, label='Model trajectory')
    ax.vlines(dates, true_stock, readings, color='#af4929', lw=1)
    ax.scatter(dates, readings, color='#af4929', s=13, label='One daily assay at 20% noise')
    ax.set(xlabel='Model day', ylabel='Phytoplankton (model units)', xlim=(-1,57))
    ax.legend(frameon=False, fontsize=9)
    save(fig, 'observation-process.svg')


if __name__ == '__main__':
    runs=trajectories()
    a=runs[2][:,:2]
    for start,span,n in [(0,560,57),(0,560,9),(40,560,9),(0,80,9),(270,160,17)]:
        rows=samples(a,start,span,n)
        print('NPZ',start/10,span/10,n,pearson(rows),rows.max(axis=0))
    dense=a[:561]
    print('target',pearson(dense))
    print('all',pearson(a),spearmanr(a).statistic)
    for limit in [.1,.5]:
        censored=np.where(a<limit,0,a)
        print('censor',limit,(censored==0).any(axis=1).sum(),(censored==0).all(axis=1).sum(),pearson(censored))
    trials = design_trials(a)
    for row in trials:
        print(row['cv'],row['design'],*[round(row[k],3) for k in ('median','q10','q90','error','edge')])
    make_figures(runs, trials)

    # Axis occupancy, thresholding and supplementary comparisons in the report.
    low = a < .1*a.max(axis=0)
    print('L shape: near an axis, both above half maximum', low.any(axis=1).sum(),
          (a > .5*a.max(axis=0)).all(axis=1).sum())
    daily = a[:561:10]
    with_gap = daily[(np.arange(len(daily)) < 30) | (np.arange(len(daily)) > 44)]
    print('15-day gap',len(with_gap),pearson(with_gap),with_gap.max(axis=0))
    for n in [17,18]:
        print('regular schedule',n,pearson(samples(a,0,560,n)))
    for start in [10,30]:
        print('Lotka window',start/10,pearson(samples(runs[0],start,30,16)))
    for interval in [10,40]:
        xy = runs[0][::interval]-1
        cross = xy[:-1,0]*xy[1:,1]-xy[:-1,1]*xy[1:,0]
        print('orbit directions',interval/10,(cross>0).sum(),(cross<0).sum())
    grazers = runs[4][:,[1,2]]
    for z in [grazers,grazers[(grazers > .1).all(axis=1)]]:
        print('grazer pair',len(z),pearson(z),spearmanr(z).statistic)
    indirect = runs[3][:,[0,2]]
    print('indirect edge',pearson(samples(indirect,30,30,16)),pearson(indirect))
    print('two biomass shares',pearson(a/a.sum(axis=1,keepdims=True)))
