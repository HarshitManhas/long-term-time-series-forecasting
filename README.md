# Long-term time series forecasting on ETTh1

**How much history helps predict the next 30 days of oil temperature?**

[Open the live dashboard](https://etth1-forecast-lab.vercel.app/) · [Run in Colab](https://colab.research.google.com/github/HarshitManhas/long-term-time-series-forecasting/blob/main/Project_3_ETTh1.ipynb) · [Executed notebook](Project_3_ETTh1.ipynb) · [Downloadable explorer](Forecast_explorer.html) · [Results](#results) · [Run locally](#run-locally) · [Tests](#tests)

A compact PatchTST model with 30 days of history was the best candidate on validation. On the test period, that same model missed by 2.580 OT units on average over 30-day forecasts. Holding the last observed temperature constant achieved 2.468. This experiment lets you inspect where the ranking changed.

## Try the demo

[Explore the saved forecasts](https://etth1-forecast-lab.vercel.app/) or open `Forecast_explorer.html` locally in a browser. The dashboard uses precomputed predictions for 91 forecast dates. [Download the evaluation metrics](https://etth1-forecast-lab.vercel.app/metrics.csv) for all three input scenarios.

1. Start with the validation pick. Select **30 days** for the forecast length and 24 October 2017 for the start.
2. Choose the **Transformer** cell in the 30-day history column. Compare the forecast with the observation around day 25.
3. Keep a 30-day forecast and switch the RNN from 14 to 30 days of history. Its error increases substantially.
4. Try **Added noise** and **Missing readings** to see how input quality affects the table. The line chart uses clean inputs throughout. The date slider changes the individual example. The table summarizes all 91 starts.

## Results

The table shows the lowest observed **test** MAE at each horizon across all tested configurations. These comparisons are descriptive. The model chosen before inspecting the test period is shown separately.

| Forecast length | Lowest test MAE | History | MAE | Validation pick MAE | Last value MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 days | PatchTST | 4 days | 1.665 | 1.941 | 1.815 |
| 8 days | Mamba | 14 days | 1.871 | 2.153 | 2.150 |
| 14 days | Mamba | 14 days | 1.966 | 2.271 | 2.363 |
| 30 days | Transformer | 30 days | 2.061 | 2.580 | 2.468 |

![Test MAE at 30 days of history and the first validation-selected forecast](results/benchmark.png)

[Full metrics](results/metrics.csv) · [Validation and training times](results/validation.csv) · [Learning curves](results/training.csv) · [Single-forecast latency](results/latency.csv)

## Data and experiment

The [ETDataset](https://github.com/zhouhaoyi/ETDataset) ETTh1 file contains 17,420 consecutive hours, six load channels and transformer oil temperature (OT). The target is OT in its original units. The experiment uses the conventional ETT boundaries based on blocks of 30 days. The last 3,020 hours are unused in the benchmark.

| Target period | Hours | Forecast starts | Step |
| --- | ---: | ---: | ---: |
| Train, 1 Jul 2016 – 25 Jun 2017 | 8,640 | 1,201 | 6 hours |
| Validation, 26 Jun – 23 Oct 2017 | 2,880 | 91 | 24 hours |
| Test, 24 Oct 2017 – 20 Feb 2018 | 2,880 | 91 | 24 hours |

The first 720 training hours supply initial history. Every configuration uses identical forecast starts. At each start the model receives 96, 336 or 720 previously observed hours. The label begins at that start and ends 719 hours later. All targets stay in their split. At successive test starts, newly observed history becomes available without retraining. The windows overlap, so the 91 test starts are correlated.

### Architectures

| Model | Representation |
| --- | --- |
| RNN | A sequence of daily vectors containing all seven variables |
| LSTM | Daily vectors with gated hidden and cell states |
| Transformer | Four-head attention over daily tokens with learned positions |
| Mamba | Causal convolution and selective updates over days, with an explicit PyTorch scan |
| PatchTST variant | OT-only patches, attention and a compressed flattening head |
| iTransformer variant | Each variable's full history becomes one token, with attention across variables |

All learned models normalize each observed window per channel and restore the OT scale after forecasting. A single direct head predicts all 720 values. We score prefixes of 96, 192, 336 and 720 hours. Early hours therefore contribute to multiple horizons. The three controls hold the latest value, repeat the last day or use the historical average for each hour of the day.

Each model and context pair uses six epochs, seed 42, AdamW and Smooth L1 loss. We keep the checkpoint with the smallest mean of the four validation MAEs. The selection rule also compares baselines. The reference run used CPU with two threads. Latency is the median of ten timed single-forecast calls following two warm-ups. The CUDA memory field is empty on CPU.

**Stress tests.** Noise adds independent Gaussian errors with a standard deviation of 10% of each channel's training spread. Missing readings mask approximately 10% of individual values and forward-fill from the past. Each model sees the same corrupted timeline. All targets remain clean.

**Limitations.** This first benchmark uses one dataset, one seed, compact models and a short training budget. Architectures differ in input channels and parameter counts. Raw OT errors and daily forecast starts differ from normalized multivariate ETT leaderboard protocols. The Python Mamba scan does not measure optimized kernel speed.

## Google Colab

Upload [Project_3_ETTh1.ipynb](Project_3_ETTh1.ipynb) to [Google Colab](https://colab.research.google.com/) and select **Runtime → Run all**. The notebook downloads the CSV, verifies its checksum and exports `forecast_results.zip`. The saved notebook already contains plots and tables. Use the validation data to develop new experiments before checking a fresh holdout.

## Run locally

Use Python 3.12. The package includes all checkpoints, scores and clean forecasts. Downloading the data requires internet access once. Run in a separate copy if you want to keep the bundled run unchanged.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from benchmark import read_ett; print(read_ett().shape)"
python predict.py ETTh1.csv --horizon 96 --out forecast.csv
```

On Windows PowerShell use `.venv/Scripts/Activate.ps1`. The prediction command uses the final available observations in the provided file, including any rows beyond the benchmark. Those future predictions have no supplied ground truth. The input CSV needs ascending hourly rows with columns `date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`. The default model and history come from [config.json](results/config.json).

```bash
python predict.py ETTh1.csv --model Mamba --context 336 --horizon 720 --out mamba.csv
python benchmark.py
python viewer.py
```

The last two commands retrain and rebuild the offline HTML. Forecast curves in the viewer use 0.01 display precision. Metrics are computed using the original predictions.

## Tests

```bash
python -m unittest -v
```

Seven checks cover temporal boundaries, seasonal alignment, causal imputation, validation selection, replay of all saved models and baselines, unperturbed metrics and CSV inference timing.

## Code guide

| File | Purpose |
| --- | --- |
| [benchmark.py](benchmark.py) | Data checks, windowing, training, selection and evaluation |
| [predict.py](predict.py) | Load a checkpoint and forecast from a local CSV |
| [viewer.py](viewer.py) | Generate the offline HTML from saved predictions |
| [test_benchmark.py](test_benchmark.py) | Regression tests |
| [results/](results/) | 18 checkpoints, configuration, scores and forecast arrays |

## References

[Informer and ETT](https://arxiv.org/abs/2012.07436) · [PatchTST](https://arxiv.org/abs/2211.14730) · [iTransformer](https://arxiv.org/abs/2310.06625) · [Mamba](https://arxiv.org/abs/2312.00752)
