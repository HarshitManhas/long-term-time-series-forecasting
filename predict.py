"""Run a trained model on a local, hourly, ETTh1-format CSV."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
from benchmark import FEATURES, HORIZONS, AHEAD, NEURAL, BASELINES, LOOKBACKS, open_model, predict

def forecast(frame, folder, name=None, context=None, horizon=AHEAD):
    cfg = json.loads((Path(folder)/'config.json').read_text())
    name = name or cfg['model']
    context = context or cfg['context']
    if name not in NEURAL+BASELINES or context not in LOOKBACKS or horizon not in HORIZONS:
        raise ValueError('Unsupported configuration')
    recent = frame.tail(context)
    if len(recent) != context or not recent.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f'Need {context} consecutive hourly observations in ascending order')
    values = recent[FEATURES].to_numpy(dtype='float32')
    if not np.isfinite(values).all():
        raise ValueError('Input measurements must be finite')
    result = predict(open_model(name,context,folder),torch.tensor(values).unsqueeze(0))
    future = pd.date_range(recent.index[-1]+pd.Timedelta(hours=1),periods=horizon,freq='h')
    return pd.DataFrame({'date':future,'forecast_OT':result[0,:horizon].numpy(),'model':name,'context':context})

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',type=Path)
    parser.add_argument('--model',choices=NEURAL+BASELINES)
    parser.add_argument('--context',type=int,choices=LOOKBACKS)
    parser.add_argument('--horizon',type=int,choices=HORIZONS,default=AHEAD)
    parser.add_argument('--out',type=Path,default=Path('forecast.csv'))
    args = parser.parse_args()
    if args.csv.resolve()==args.out.resolve():
        parser.error('Use a separate output file')
    df = pd.read_csv(args.csv,parse_dates=['date'],index_col='date')
    folder = Path(__file__).resolve().parent/'results'
    result = forecast(df,folder,args.model,args.context,args.horizon)
    result.to_csv(args.out,index=False)
    print(result.head().to_string(index=False))
    print(f'Saved {len(result)} hours to {args.out}')
