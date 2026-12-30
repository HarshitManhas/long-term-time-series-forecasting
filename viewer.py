"""Bundle the reference run as one local HTML file."""
import base64
from pathlib import Path
import json
import numpy as np
import pandas as pd
from benchmark import OUT, BASELINES, NEURAL, AHEAD, read_ett

def build():
    cfg = json.loads((OUT/'config.json').read_text())
    saved = np.load(OUT/'predictions.npz')
    df = read_ett()
    start = int(saved['starts'][0])
    def pack(arr):
        # The viewer uses centi-units only for display. Metrics use original floats.
        val = np.rint(arr*100)
        assert np.max(np.abs(val))<32767
        return base64.b64encode(val.astype('<i2').tobytes()).decode()
    models = list(NEURAL+BASELINES)
    cfg.update(models=models, actual=pack(df.OT.to_numpy()[start-720:int(saved['starts'][-1])+AHEAD]),
               dates=[str(df.index[t].date()) for t in saved['starts']],
               pred={f'{k}_{w}':pack(saved[f'{k}_{w}']) for k in models for w in cfg['lookbacks']},
               metrics=pd.read_csv(OUT/'metrics.csv').round(5).to_dict('records'))
    template=Path('viewer.template.html').read_text()
    Path('Forecast_explorer.html').write_text(template.replace('/*DATA*/',json.dumps(cfg,separators=(',',':'))))

if __name__=='__main__':
    build()
