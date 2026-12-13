# Estimating Burgers’ viscosity from sparse, noisy measurements

**ENM 5310 · Final project · Fall 2026**

This project estimates the viscosity in the one-dimensional Burgers equation from sparse, noisy observations. It compares a PDE-constrained maximum a posteriori estimator with an inverse physics-informed neural network (PINN) on matched data.

## Project files

| File | What to open it for |
|---|---|
| [Final report](ENM5310_Final_Report.pdf) | Methods, experimental results, failure analysis and references |
| [Standalone notebook](ENM5310_Burgers.ipynb) | Read the executed analysis, inspect the implementation, regenerate the figures or retrain all variants |
| [Full project archive](ENM5310_Burgers_Project.zip) | Python source files, dependency versions, recorded runs, parameter checkpoints, tables, figures and LaTeX source |

## Run the notebook

1. Download the notebook above and open it in [Google Colab](https://colab.research.google.com/) using **File → Upload notebook**, or open it in Jupyter.
2. Keep `FULL_RETRAIN = False` and select **Run all**. This regenerates the observations, refits the 12 classical cases, evaluates the 12 primary PINN checkpoints and rebuilds the figures. The ablations and longer training runs use the recorded results.
3. For a complete training run, set `FULL_RETRAIN = True` and run all cells again. This includes the independent penalty selection, 48 neural fits and three optimization restarts. This mode takes considerably longer.

The notebook contains all required data-generation routines and recorded primary weights. No other downloads are needed for replay apart from any missing Python packages.

## Run the source locally

Download and extract the full project archive. Open the enclosed `ENM5310_Burgers` directory in a terminal. The tested environment was Python 3.12 on Linux with CPU execution.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_results.py
python analysis.py
```

For a new full training run, use `python reproduce.py --out reproduction --workers 1` from that same directory. The inner README describes the settings, file formats and checks.

## Main finding

The numerical estimator had lower viscosity error in all 12 paired trials. Across these trials the median absolute relative error was 4.47% for the PDE estimator and 40.13% for the inverse PINN. All 48 neural fits reached the specified L-BFGS-B iteration limit. The report examines the effects of residual weighting, prior removal and additional training.
