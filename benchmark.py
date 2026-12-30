"""Project 3. Direct hourly forecasting of ETTh1 oil temperature."""
# %% setup
from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

URL = 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv'
DIGEST = 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066'
FEATURES = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
LOOKBACKS = (96, 336, 720)
HORIZONS = (96, 192, 336, 720)
AHEAD = max(HORIZONS)
SPLITS = {'train': (0, 8640), 'validation': (8640, 11520), 'test': (11520, 14400)}
NEURAL = ('RNN', 'LSTM', 'Transformer', 'Mamba', 'PatchTST', 'iTransformer')
BASELINES = ('Last value', 'Repeat day', 'Mean day')
SEED, EPOCHS, BATCH = 42, 6, 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUT = Path('results')

def read_ett(path='ETTh1.csv'):
    path = Path(path)
    if not path.exists():
        tmp = path.with_suffix('.part')
        urlretrieve(URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError('Unexpected ETT archive revision')
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Expected the original ETTh1 CSV from ETDataset')
    df = pd.read_csv(path, parse_dates=['date']).set_index('date')[FEATURES]
    assert df.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert len(df) >= SPLITS['test'][1] and np.isfinite(df.to_numpy()).all()
    return df

# %% data
def origins(split):
    start, stop = SPLITS[split]
    # Same target dates even for the shortest histories.
    return torch.arange(max(start, max(LOOKBACKS)), stop-AHEAD+1,
                        6 if split == 'train' else 24)

def windows(data, split, context):
    t = origins(split)
    x = data[t[:,None] + torch.arange(-context, 0)]
    y = data[t[:,None] + torch.arange(AHEAD), -1]
    assert t[0] >= context and t[-1]+AHEAD <= SPLITS[split][1]
    return x, y

def baseline(name, x):
    ot = x[:, :, -1]
    if name == 'Last value':
        return ot[:, -1:].expand(-1, AHEAD)
    if name == 'Repeat day':
        return ot[:, -24:].repeat(1, AHEAD//24)
    if name == 'Mean day':
        return ot.reshape(len(x), -1, 24).mean(1).repeat(1, AHEAD//24)
    raise ValueError(name)

# %% scan
class MambaBlock(nn.Module):
    def __init__(self, d, n=8):
        super().__init__()
        h = 2*d
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d,2*h)
        self.conv = nn.Conv1d(h,h,4,padding=3,groups=h)
        self.select = nn.Linear(h,2*n+2,bias=False)
        self.step = nn.Linear(2,h)
        nn.init.constant_(self.step.bias,-3.)
        self.logA = nn.Parameter(torch.arange(1,n+1.).log().repeat(h,1))
        self.skip = nn.Parameter(torch.ones(h))
        self.out = nn.Linear(h,d)

    def forward(self,x):
        u, gate = self.project(self.norm(x)).chunk(2,-1)
        u = F.silu(self.conv(u.transpose(1,2))[:,:,:x.size(1)].transpose(1,2))
        n = self.logA.size(1)
        r,b,c = self.select(u).split([2,n,n],-1)
        dt = F.softplus(self.step(r))
        A = -self.logA.exp()
        state = u.new_zeros(len(x),u.size(-1),n)
        outputs = []
        for t in range(x.size(1)):
            delta = dt[:,t,:,None]
            state = (delta*A).exp()*state + delta*u[:,t,:,None]*b[:,t,None,:]
            outputs.append((state*c[:,t,None,:]).sum(-1))
        y = torch.stack(outputs,1) + self.skip*u
        return x + self.out(y*F.silu(gate))

# %% models
class DirectForecast(nn.Module):
    """Compact versions of six temporal models sharing a direct OT forecast task."""
    def __init__(self, kind, context, width=32):
        super().__init__()
        self.kind = kind
        self.context = context
        days = context//24
        if kind == 'iTransformer':
            self.embed = nn.Linear(context, width)
        elif kind == 'PatchTST':
            self.embed = nn.Linear(24, width)
        else:
            self.embed = nn.Linear(24*len(FEATURES), width)
        if kind in ('RNN','LSTM'):
            self.core = getattr(nn,kind)(width,width,batch_first=True)
        elif kind == 'Mamba':
            self.core = MambaBlock(width, n=4)
        elif kind in ('Transformer','iTransformer','PatchTST'):
            if kind != 'iTransformer':
                self.pos = nn.Parameter(torch.randn(1,days,width)*0.02)
            self.core = nn.TransformerEncoderLayer(width, 4, 64, dropout=0.1,
                                                    batch_first=True, activation='gelu')
        else:
            raise ValueError(kind)
        if kind == 'PatchTST':
            # Compress each patch before flattening to keep the CPU lab small.
            self.squeeze = nn.Linear(width,4)
        size = 4*days if kind == 'PatchTST' else width
        self.head = nn.Sequential(nn.LayerNorm(size),nn.Linear(size,AHEAD))

    def forward(self, x):
        # Reversible per-window normalization. No target or future loads enter here.
        center = x.mean(dim=1, keepdim=True)
        scale = x.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-4)
        z = (x-center)/scale
        if self.kind == 'iTransformer':
            # One token per variable. OT comes last.
            h = self.core(self.embed(z.transpose(1,2)))[:, -1]
        elif self.kind == 'PatchTST':
            patches = z[:,:,-1].reshape(len(x), -1, 24)
            seq = self.core(self.embed(patches)+self.pos)
            h = self.squeeze(seq).flatten(1)
        else:
            tokens = self.embed(z.reshape(len(x), -1, 24*len(FEATURES)))
            if self.kind in ('RNN','LSTM'):
                seq,_ = self.core(tokens)
            elif self.kind == 'Transformer':
                seq = self.core(tokens+self.pos)
            else:
                seq = self.core(tokens)
            h = seq[:, -1]
        return self.head(h)*scale[:,:, -1] + center[:,:, -1]

# %% training
def predict(model, x):
    if isinstance(model, str):
        return baseline(model, x)
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(BATCH)])

def validation_score(pred, actual):
    # Equal weight per horizon, so early forecasts contribute to more terms.
    return np.mean([(pred[:,:h]-actual[:,:h]).abs().mean().item() for h in HORIZONS])

def fit_one(kind, context, training, validation):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = DirectForecast(kind,context).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(),lr=0.003)
    x,y = training
    vx,vy = validation
    losses = []
    best = float('inf')
    if DEVICE.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        model.train()
        total = 0.
        for ids in torch.randperm(len(x),generator=rng).split(BATCH):
            xb,yb = x[ids].to(DEVICE),y[ids].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(xb),yb,beta=1.)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total += loss.item()*len(ids)
        score = validation_score(predict(model,vx),vy)
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation error')
        losses.append([context,kind,epoch,total/len(x),score])
        if score < best:
            best, best_epoch = score, epoch
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    seconds = time.perf_counter()-start
    model.load_state_dict(weights)
    torch.save(weights,OUT/f'{kind}_{context}.pt')
    peak = torch.cuda.max_memory_allocated()/2**20 if DEVICE.type=='cuda' else None
    return model, losses, best_epoch, seconds, peak

def open_model(name, context, folder=OUT):
    if name in BASELINES:
        return name
    model = DirectForecast(name,context)
    state = torch.load(Path(folder)/f'{name}_{context}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state)
    return model.eval().to(DEVICE)

def run_validation(data):
    OUT.mkdir(exist_ok=True)
    history,rows = [],[]
    for context in LOOKBACKS:
        training = windows(data,'train',context)
        valid = windows(data,'validation',context)
        for name in BASELINES+NEURAL:
            if name in BASELINES:
                model, epoch, seconds, params, peak = name,0,0.,0,None
            else:
                model,logs,epoch,seconds,peak = fit_one(name,context,training,valid)
                params = sum(p.numel() for p in model.parameters())
                history.extend(logs)
            score = validation_score(predict(model,valid[0]),valid[1])
            rows.append([name,context,score,epoch,params,seconds,peak])
            print(f'{context:3} h   {name:13}   validation {score:.3f}   {seconds:.1f} s',flush=True)
            del model
    pd.DataFrame(history,columns=['context','model','epoch','train_loss','validation_mae']).to_csv(
        OUT/'training.csv',index=False)
    val = pd.DataFrame(rows,columns=['model','context','validation_mae','epoch','parameters',
                                      'training_seconds','cuda_peak_mib'])
    val.to_csv(OUT/'validation.csv',index=False)
    choice = val.loc[val.validation_mae.idxmin()]
    metadata = dict(model=choice.model,context=int(choice.context),seed=SEED,epochs=EPOCHS,
                    horizons=HORIZONS,lookbacks=LOOKBACKS,features=FEATURES,device=str(DEVICE),
                    version=str(torch.__version__),splits=SPLITS)
    (OUT/'config.json').write_text(json.dumps(metadata,indent=2))
    return val, metadata

# %% evaluation
def perturbed(data):
    """Stress the observed history only. Use a common timeline for all models."""
    scale = data[:SPLITS['train'][1]].std(dim=0)
    rng = torch.Generator().manual_seed(SEED+1)
    noisy = data + 0.1*scale*torch.randn(data.shape,generator=rng)
    mask = torch.rand(data.shape,generator=rng)<0.10
    mask[0] = False
    ids = torch.arange(len(data))[:,None].expand_as(data)
    observed = ids.masked_fill(mask,0).cummax(dim=0).values
    return {'clean':data, 'noise':noisy, 'missing':data.gather(0,observed)}

def measure(model, x):
    # Wall time for one 720-value forecast including the host-to-device round trip.
    timings=[]
    for _ in range(12):
        start = time.perf_counter()
        predict(model,x[:1])
        timings.append((time.perf_counter()-start)*1000)
    return float(np.median(timings[2:]))

def evaluate(data):
    scenarios = perturbed(data)
    records,forecasts,latencies = [],{},[]
    for context in LOOKBACKS:
        batches = {key:windows(s,'test',context)[0] for key,s in scenarios.items()}
        _,truth = windows(data,'test',context)
        for name in BASELINES+NEURAL:
            model = open_model(name,context)
            latencies.append([name,context,measure(model,batches['clean'])])
            for scenario,inputs in batches.items():
                pred = predict(model,inputs)
                if scenario=='clean':
                    forecasts[f'{name}_{context}'] = pred.numpy()
                assert pred.shape==truth.shape and torch.isfinite(pred).all()
                for horizon in HORIZONS:
                    error = (pred-truth)[:,:horizon].double()
                    mse = error.square().mean().item()
                    records.append([scenario,name,context,horizon,error.abs().mean().item(),
                                    mse,np.sqrt(mse),error.mean().item()])
            del model
    metrics = pd.DataFrame(records,columns=['scenario','model','context','horizon','MAE','MSE','RMSE','bias'])
    metrics.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(latencies,columns=['model','context','median_ms']).to_csv(OUT/'latency.csv',index=False)
    np.savez_compressed(OUT/'predictions.npz',**forecasts,actual=truth.numpy(),
                        starts=origins('test').numpy())
    return metrics,forecasts,truth.numpy()

# %% visual
def plot_comparison(df, metrics, forecasts, truth, config, index=0):
    import matplotlib.pyplot as plt
    context,name = config['context'],config['model']
    clean = metrics[metrics.scenario=='clean']
    fig,(ax,bx) = plt.subplots(1,2,figsize=(13,4.6),layout='constrained',
                               gridspec_kw={'width_ratios':[1,1.45]})
    tab = clean[clean.context==context].pivot(index='model',columns='horizon',values='MAE')
    tab = tab.loc[tab.mean(axis=1).sort_values().index]
    im=ax.imshow(tab,cmap='YlGnBu',aspect='auto')
    for i,row in enumerate(tab.values):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',
                    color='white' if im.norm(v)>.58 else '#163349')
    ax.set(xticks=range(len(tab.columns)),xticklabels=tab.columns,
           yticks=range(len(tab)),yticklabels=tab.index,xlabel='Hours forecast',
           title=f'Test MAE  /  {context} hours of history')
    start = int(origins('test')[index])
    seen = min(context,168)
    bx.plot(np.arange(-seen,0)/24,df.OT.iloc[start-seen:start],color='#64748b',label='Recent history')
    bx.plot(np.arange(AHEAD)/24,truth[index],color='#163349',lw=1.1,label='Observed')
    bx.plot(np.arange(AHEAD)/24,forecasts[f'{name}_{context}'][index],color='#e86838',label=name)
    bx.axvline(0,color='#64748b',ls='--',lw=1)
    bx.set(title=f'Forecast from {df.index[start]:%d %b %Y}',xlabel='Days from forecast start',ylabel='Oil temperature (OT)')
    bx.legend(frameon=False,ncol=3,fontsize=8)
    fig.savefig(OUT/'benchmark.png',dpi=150,bbox_inches='tight')
    plt.show()

# %% cli
if __name__ == '__main__':
    df = read_ett()
    data = torch.tensor(df.values,dtype=torch.float32)
    validation,config = run_validation(data)
    metrics,forecasts,truth = evaluate(data)
    print('Validation selection',config['model'],config['context'])
    plot_comparison(df,metrics,forecasts,truth,config)
