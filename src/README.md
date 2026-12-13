# Python implementation

These scripts match the full project archive. To check existing results, extract the [archive](../ENM5310_Burgers_Project.zip) and work from its top-level project directory. It also includes measurement data, checkpoints, figures and a detailed README. To start without archived results, install the packages listed in requirements.txt and run `python reproduce.py --out reproduction --workers 1` here.

- [classical.py](classical.py) and [diagnostics.py](diagnostics.py) implement the numerical reference, estimation and sensitivity checks.
- [pinn.py](pinn.py) defines the inverse network, loss, pilot and optimizer.
- [continuation.py](continuation.py), [budget.py](budget.py) and [uninterrupted.py](uninterrupted.py) evaluate how optimization history changes viscosity estimates.
- [inner_check.py](inner_check.py) and [pilot_check.py](pilot_check.py) test grid resolution, field derivatives and penalty selection.
- [analysis.py](analysis.py), [layer_plot.py](layer_plot.py) and [budget_analysis.py](budget_analysis.py) produce the figures and analysis tables.
- [check_results.py](check_results.py) and [check_budget.py](check_budget.py) verify stored values against parameters and data.
