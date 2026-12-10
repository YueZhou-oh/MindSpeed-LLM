#!/usr/bin/env python3
"""Merge independently evaluated token partitions, report routing metrics, plot.

Requires numpy pandas matplotlib; does not import Torch, Megatron or torch_npu.
All per-layer metrics are computed AFTER summing assignments across ranks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from routing_core import metrics, js_divergence, scheduling


def load_run(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest.get('schema') != 1 or not manifest.get('completed'):
        raise ValueError('Unsupported or incomplete run')
    world, layers, experts = [manifest[k] for k in ('world_size','num_layers','num_experts')]
    if world != manifest['ep'] or experts % world:
        raise ValueError('Unsupported EP layout in manifest')
    n, length, k = len(manifest['samples']), manifest['sequence_length'], manifest['topk']
    indices, counts, mass, entropy, execution, owners = [], [], [], [], [], []
    for rank in range(world):
        with np.load(root/f'rank_{rank:05d}.npz', allow_pickle=False) as z:
            if int(z['schema']) != 1 or int(z['rank']) != rank:
                raise ValueError('Rank/shard schema mismatch')
            ep_rank = int(z['expert_rank']); owners.append(ep_rank)
            plan = np.asarray(scheduling(n,world,rank))
            if not np.array_equal(z['sample_indices'],plan):
                raise ValueError('Duplicate, missing or reordered sample assignments')
            for key in ('counts','execution_counts','gate_mass'):
                if z[key].shape != (len(plan),layers,experts):
                    raise ValueError(f'Invalid {key} shape in rank {rank}')
            if z['token_gate_entropy_sum'].shape != (len(plan),layers):
                raise ValueError('Invalid entropy shape')
            c,g,e,h = [z[x].copy() for x in ('counts','gate_mass','execution_counts','token_gate_entropy_sum')]
            if (not np.issubdtype(c.dtype,np.integer) or not np.issubdtype(e.dtype,np.integer)
                    or (c < 0).any() or (e < c).any() or not np.isfinite(g).all() or (g < 0).any()
                    or not np.isfinite(h).all()):
                raise ValueError('Invalid collected statistics')
            for row, sample in enumerate(plan):
                tokens = manifest['samples'][sample]['tokens'] if sample >= 0 else 0
                if not np.all(c[row].sum(-1) == tokens*k):
                    raise ValueError('Wrong token/assignment totals (possible duplication or dropping)')
                if not np.all(e[row].sum(-1) == length*k):
                    raise ValueError('Executed-token totals do not match padded input length')
                if (h[row] < -1e-5).any() or (h[row] > tokens*1.0001+1e-5).any():
                    raise ValueError('Invalid normalized per-token gate entropy')
                if tokens and (g[row].sum(-1) <= 0).any():
                    raise ValueError('Missing gate mass')
                if not tokens and ((g[row] != 0).any() or (h[row] != 0).any()):
                    raise ValueError('Dummy sample leaked into content statistics')
            valid = plan >= 0
            indices.extend(plan[valid]); counts.extend(c[valid]); mass.extend(g[valid]); entropy.extend(h[valid])
            execution.append(e)
    if sorted(owners) != list(range(world)):
        raise ValueError('Expert-rank owners are not unique')
    if sorted(indices) != list(range(n)):
        raise ValueError('Sample coverage failed')
    order = np.argsort(indices)
    return manifest, np.asarray(counts)[order], np.asarray(mass)[order], np.asarray(entropy)[order], np.stack(execution)


def scopes(manifest):
    domains = np.array([r['domain'] for r in manifest['samples']])
    yield 'overall', 'ALL', np.arange(len(domains))
    for domain in sorted(set(domains)):
        yield 'domain', domain, np.flatnonzero(domains == domain)


def summarize(root, out, baseline=None):
    m,c,g,h,execution = load_run(root)
    out = Path(out);out.mkdir(parents=True,exist_ok=True)
    layers, experts, k, ep = [m[x] for x in ('num_layers','num_experts','topk','ep')]
    nlocal = experts//ep
    layer_rows,expert_rows,device_rows,sequence_rows,batch_rows = [],[],[],[],[]
    for kind,label,idx in scopes(m):
        cc,gg = c[idx].sum(0),g[idx].astype(np.float64).sum(0)
        total_tokens = sum(m['samples'][i]['tokens'] for i in idx)
        for l in range(layers):
            row = dict(scope=kind,domain=label,layer=l,**metrics(cc[l],gg[l],k))
            row['mean_normalized_token_gate_entropy'] = h[idx,l].sum()/total_tokens
            layer_rows.append(row)
            for e in range(experts):
                expert_rows.append(dict(scope=kind,domain=label,layer=l,expert=e,
                    assignments=int(cc[l,e]),token_fraction=cc[l,e]/total_tokens,
                    assignment_share=cc[l,e]/cc[l].sum(),relative_load=cc[l,e]/cc[l].mean(),
                    gate_mass=gg[l,e],gate_mass_share=gg[l,e]/gg[l].sum()))
            device_counts = cc[l].reshape(ep,nlocal).sum(-1)
            for r in range(ep):
                device_rows.append(dict(scope=kind,domain=label,layer=l,expert_rank=r,
                    assignments=int(device_counts[r]),relative_device_load=device_counts[r]/device_counts.mean()))
    for i,sample in enumerate(m['samples']):
        for l in range(layers):
            sequence_rows.append(dict(id=sample['id'],domain=sample['domain'],layer=l,
                                      **metrics(c[i,l],g[i,l],k),
                                      mean_normalized_token_gate_entropy=h[i,l]/sample['tokens']))
    rounds = execution.shape[1]
    for step in range(rounds):
        idx=np.arange(step*ep,min((step+1)*ep,len(c)))
        # One collective EP round combines the distinct sequences on all ranks.
        for mode,cc in [('content',c[idx].sum(0)),('executed_including_padding',execution[:,step].sum(0))]:
            for l in range(layers):
                devices=cc[l].reshape(ep,nlocal).sum(-1)
                batch_rows.append(dict(round=step,mode=mode,layer=l,**metrics(cc[l],topk=k),
                                       device_load_cv=devices.std()/devices.mean(),
                                       max_device_load_ratio=devices.max()/devices.mean()))
    tables = dict(layer_metrics=layer_rows,expert_loads=expert_rows,device_loads=device_rows,
                  sequence_metrics=sequence_rows,batch_metrics=batch_rows)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    comparison_rows=[]
    if baseline:
        b,bc,bg,bh,be=load_run(baseline)
        for key in ('input_sha256','num_layers','num_experts','topk','ep','world_size',
                    'sequence_length','routing_type','norm_topk_prob','router_score_function',
                    'expert_bias','router_scaling_factor','samples'):
            if m[key] != b[key]:
                raise ValueError(f'Baseline differs in {key}; compare exactly matched inputs and routing settings')
        delta_rows=[]
        for kind,label,idx in scopes(m):
            aa,bb=bc[idx].sum(0),c[idx].sum(0)
            for l in range(layers):
                ma,mb=metrics(aa[l]),metrics(bb[l])
                comparison_rows.append(dict(scope=kind,domain=label,layer=l,
                    baseline_step=b['checkpoint_step'],current_step=m['checkpoint_step'],
                    baseline_cv=ma['load_cv'],current_cv=mb['load_cv'],
                    cv_delta=mb['load_cv']-ma['load_cv'],
                    baseline_entropy=ma['normalized_load_entropy'],
                    current_entropy=mb['normalized_load_entropy'],
                    load_js_divergence_nats=js_divergence(aa[l],bb[l])))
                for e in range(experts):
                    ra,rb=aa[l,e]/aa[l].mean(),bb[l,e]/bb[l].mean()
                    delta_rows.append(dict(scope=kind,domain=label,layer=l,expert=e,
                                           baseline_relative_load=ra,current_relative_load=rb,relative_load_delta=rb-ra))
        pd.DataFrame(comparison_rows).to_csv(out/'checkpoint_comparison.csv',index=False)
        pd.DataFrame(delta_rows).to_csv(out/'expert_load_changes.csv',index=False)
    plot(tables,out,comparison_rows)
    overview=dict(checkpoint_step=m['checkpoint_step'],samples=len(c),
                  valid_tokens=sum(x['tokens'] for x in m['samples']),
                  input_sha256=m['input_sha256'],layers=layers,experts=experts,
                  note='Population CV; entropy of aggregate assignment shares; gate entropy is normalized over selected top-k. '
                       'Content statistics exclude input padding and dummy samples. Executed statistics include them. '
                       'No tokenwise checkpoint route overlap or capacity-drop estimates are claimed.')
    (out/'summary.json').write_text(json.dumps(overview,indent=2))
    print(json.dumps(overview,indent=2))
    return tables


def plot(tables,out,comparison):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    e=pd.DataFrame(tables['expert_loads']);e=e[e.scope=='overall']
    dev=pd.DataFrame(tables['device_loads']);dev=dev[dev.scope=='overall']
    lay=pd.DataFrame(tables['layer_metrics']);lay=lay[lay.scope=='overall']
    fig,axes=plt.subplots(1,2,figsize=(16,6),constrained_layout=True)
    for ax,frame,column,value,title in [
        (axes[0],e,'expert','relative_load','Expert load / uniform load'),
        (axes[1],dev,'expert_rank','relative_device_load','Expert-rank load / uniform load')]:
        a=frame.pivot(index='layer',columns=column,values=value)
        im=ax.imshow(a.to_numpy(),aspect='auto',interpolation='nearest',cmap='viridis',vmin=0)
        ax.set(title=title,xlabel=column,ylabel='Layer (zero-based)')
        yy=np.linspace(0,len(a.index)-1,min(len(a.index),9),dtype=int)
        xx=np.linspace(0,len(a.columns)-1,min(len(a.columns),9),dtype=int)
        ax.set_yticks(yy,labels=a.index[yy]);ax.set_xticks(xx,labels=a.columns[xx])
        fig.colorbar(im,ax=ax)
    fig.savefig(out/'load_heatmaps.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,4),constrained_layout=True)
    axes[0].plot(lay.layer,lay.load_cv,label='Current',marker='.')
    axes[1].plot(lay.layer,lay.normalized_load_entropy,label='Current',marker='.')
    if comparison:
        b=pd.DataFrame(comparison);b=b[b.scope=='overall']
        axes[0].plot(b.layer,b.baseline_cv,label='Baseline',marker='.')
        axes[1].plot(b.layer,b.baseline_entropy,label='Baseline',marker='.')
    for ax,title in zip(axes,['Load coefficient of variation','Normalized aggregate load entropy']):
        ax.set(title=title,xlabel='Layer (zero-based)');ax.grid(ls='--',alpha=.3);ax.legend()
    fig.savefig(out/'layer_balance.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True)
    p.add_argument('--out')
    p.add_argument('--baseline',help='Optional earlier run with identical prepared inputs/settings')
    a=p.parse_args();summarize(a.run,a.out or Path(a.run)/'summary',a.baseline)


if __name__=='__main__':
    main()
