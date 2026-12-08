"""Synthetic verification, with a held-out sample and an unmeasured point."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sparseldv_qa import select_points,graph_laplacian,reconstruct,evaluate_reconstruction

def run():
 rng=np.random.default_rng(2026);xy=np.array([(i,j) for i in np.linspace(0,1,7) for j in np.linspace(0,1,7)]);xy += np.random.default_rng(7441).uniform(-0.012, 0.012, xy.shape);f=np.linspace(30,150,121)
 shapes=np.stack([np.sin(np.pi*xy[:,0])*np.sin(np.pi*xy[:,1]),np.cos(2*np.pi*xy[:,0])*np.sin(np.pi*xy[:,1]),np.sin(np.pi*xy[:,0])*np.cos(2*np.pi*xy[:,1])],axis=1)
 h=np.stack([shapes@((1+.05*rng.normal(size=3))[:,None]/((np.array([55,95,130])[:,None])**2-f**2+1j*2*.02*np.array([55,95,130])[:,None]*f)) for _ in range(8)])
 train,truth=h[1:],h[0];q=np.ones(49);q[[10,17,24,31,38]]=0;s=select_points(train,12,q);pred=reconstruct(truth[s],s,graph_laplacian(xy));u=np.setdiff1d(np.arange(len(xy)),s);eligible=u[q[u]>0];k=int(eligible[len(eligible)//2]);assert k not in s and q[k]>0 and np.all(q[s]>0)
 return xy,f,train,truth,q,s,pred,k,evaluate_reconstruction(truth,pred,s)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',default='examples/output');a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 xy,f,train,truth,q,s,pred,k,metrics=run();fig=plt.figure(figsize=(7.1,3.8),layout='constrained');gs=fig.add_gridspec(2,2);ax=fig.add_subplot(gs[:,0]);b=fig.add_subplot(gs[0,1]);c=fig.add_subplot(gs[1,1]);ax.scatter(*xy[q>0].T,c='#b7cbd4',label='Eligible');ax.scatter(*xy[q==0].T,c='#777777',marker='x',label='Excluded');ax.scatter(*xy[s].T,facecolors='none',edgecolors='#D55E00',s=90,label='Selected');ax.scatter(*xy[k],marker='*',s=100,c='#0072B2',label='Illustrated');ax.set(xlabel='x/a',ylabel='y/b',title='A  Training-only selection',aspect='equal');ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2)
 for axx,fun in [(b,np.abs),(c,np.angle)]:
  axx.plot(f,fun(truth[k]),label='Truth');axx.plot(f,fun(pred[k]),'--',label='Reconstruction');axx.grid(alpha=.2)
 b.set(title=f'B  Eligible unmeasured point {k}',ylabel='Magnitude');b.legend(fontsize=8);c.set(xlabel='Frequency (Hz)',ylabel='Phase (rad)');fig.savefig(out/'synthetic_qa.pdf');fig.savefig(out/'synthetic_qa.svg');fig.savefig(out/'synthetic_qa.png',dpi=200);np.savez_compressed(out/'demo_input.npz',training=train,truth=truth,coordinates=xy,quality=q);(out/'synthetic_results.json').write_text(json.dumps({**metrics,'illustrated_index':k,'selected':s.tolist()},indent=2));plt.close(fig)
if __name__=='__main__':main()
