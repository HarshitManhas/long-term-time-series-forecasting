import json
import unittest
import numpy as np
import pandas as pd
import torch
from benchmark import (read_ett, origins, windows, baseline, open_model, predict, perturbed,
                       OUT, LOOKBACKS, HORIZONS, SPLITS, NEURAL, BASELINES, AHEAD)
from predict import forecast

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = read_ett()
        cls.data = torch.tensor(cls.df.values,dtype=torch.float32)
        cls.stored = np.load(OUT/'predictions.npz')
        cls.metrics = pd.read_csv(OUT/'metrics.csv')

    def test_target_periods(self):
        for split,(lo,hi) in SPLITS.items():
            t = origins(split)
            self.assertTrue((t>=lo).all() and (t+AHEAD<=hi).all())
            for context in LOOKBACKS:
                x,y = windows(self.data,split,context)
                self.assertTrue(torch.equal(x[:,-1],self.data[t-1]))
                self.assertTrue(torch.equal(x[:,0],self.data[t-context]))
                self.assertTrue(torch.equal(y[:,0],self.data[t,-1]))
                self.assertTrue(torch.equal(y[:,-1],self.data[t+AHEAD-1,-1]))

    def test_seasonal(self):
        x,_=windows(self.data,'test',96)
        pred=baseline('Repeat day',x)
        self.assertTrue(torch.equal(pred[:,-24:],x[:,-24:,-1]))
        self.assertTrue(torch.equal(pred[:,0],x[:,-24,-1]))

    def test_forward_fill_is_causal(self):
        changed=self.data.clone()
        changed[11520:]+=1000
        for scenario,values in perturbed(changed).items():
            self.assertTrue(torch.equal(values[:11520],perturbed(self.data)[scenario][:11520]))

    def test_validation_selection(self):
        table=pd.read_csv(OUT/'validation.csv')
        cfg=json.loads((OUT/'config.json').read_text())
        best=table.loc[table.validation_mae.idxmin()]
        self.assertEqual((cfg['model'],cfg['context']),(best.model,best.context))

    def test_replay(self):
        np.testing.assert_array_equal(self.stored['starts'],origins('test').numpy())
        for context in LOOKBACKS:
            x,y=windows(self.data,'test',context)
            np.testing.assert_array_equal(y.numpy(),self.stored['actual'])
            for kind in NEURAL+BASELINES:
                out=predict(open_model(kind,context),x).numpy()
                np.testing.assert_allclose(out,self.stored[f'{kind}_{context}'],atol=1e-4,rtol=1e-4)

    def test_metrics(self):
        self.assertEqual(len(self.metrics),3*len(LOOKBACKS)*len(HORIZONS)*len(NEURAL+BASELINES))
        for row in self.metrics.query("scenario=='clean'").itertuples():
            err=(self.stored[f'{row.model}_{row.context}']-self.stored['actual'])[:,:row.horizon].astype('float64')
            np.testing.assert_allclose([np.abs(err).mean(),(err**2).mean(),np.sqrt((err**2).mean()),err.mean()],
                                       [row.MAE,row.MSE,row.RMSE,row.bias])

    def test_inference(self):
        t=int(origins('test')[0])
        pred=forecast(self.df.iloc[:t],OUT)
        self.assertEqual(pred.date.iloc[0],self.df.index[t])
        key=f'{pred.model.iloc[0]}_{pred.context.iloc[0]}'
        np.testing.assert_allclose(pred.forecast_OT,self.stored[key][0],atol=1e-4)
        with self.assertRaises(ValueError):
            forecast(self.df.iloc[:t].drop(self.df.index[t-3]),OUT)

if __name__=='__main__':
    unittest.main()
