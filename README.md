# Estimating Burgers’ viscosity from sparse, noisy measurements

**ENM 5310 · Final project · Fall 2026**

Can an inverse physics-informed neural network identify viscosity when only a few measurements resolve the sharpest part of the flow? This project compares the network with a numerical PDE-constrained MAP estimator on six sampling layouts at two noise levels.

The median absolute relative viscosity error of the PINN fell from 40.13% at 1,000 L-BFGS-B steps to 10.27% at 6,000. The PDE solver's median was 4.47%. It had the smaller error in all 12 cases at the first checkpoint and in 8 at the second. All restarts reached their iteration limits. This comparison measures performance at fixed budgets and leaves convergence open.

## Project files

| File | Contents |
|---|---|
| [Final report](ENM5310_Final_Report.pdf) | Method, controlled comparisons, failure analysis and references |
| [Executed notebook](ENM5310_Burgers.ipynb) | Standalone analysis and optional retraining in Jupyter or Colab |
| [Python sources](src/) | Readable implementation, checks and dependency versions |
| [Full project archive](ENM5310_Burgers_Project.zip) | All inputs, Python scripts, fitted parameters, traces, tables, figures, notebook, report and LaTeX sources |

## Run the notebook

1. Download the notebook and use **File → Upload notebook** in [Google Colab](https://colab.research.google.com/), or open it locally in Jupyter.
2. Leave `FULL_RETRAIN = False` and run all cells on a CPU. Replay regenerates the reference checks, estimates the PDE coefficients and evaluates archived neural fits. Section 9 compares training budgets and resolves errors near the central transition.
3. Set `FULL_RETRAIN = True` only to repeat all training, which can take hours. No external dataset or cloud credentials are needed.

## Reproduce from Python

Extract the full project archive and open the README in the extracted directory. It lists the commands for checking the supplied results, regenerating plots, changing the number of iterations and training from scratch. The source directory on GitHub is a browsable copy of the scripts. Stored parameters and all measurement files are in the archive.

The initial experiment uses 800 Adam steps followed by 1,000 L-BFGS-B steps. Every primary fit was then restarted once with fresh optimizer memory. Only the two 200-site, seed 11 fits were followed to 13,000 iterations. Two controls repeat that pair without a restart through 6,000 iterations. The same standardized noise is reused across noise levels, so the 12 comparisons are dependent.
