# DSC 531 Modeling Project: IPEDS23

Michelle Messer, UNC Wilmington, Fall 2026

This project uses the IPEDS23 data built in class to answer two questions:

1. **Part 1:** How well can we predict a school's 6-year bachelor's graduation rate (`GBA6RTT`)?
2. **Part 2:** How well can we predict whether a school is public or private (`CONTROL`)?

Each part compares four models: a regularized linear model (LASSO / L1 logistic), a single decision tree, a random forest, and XGBoost.

## Results at a glance

| | Best for prediction | Best for interpretation | Main metric |
|---|---|---|---|
| Graduation rate | XGBoost (test RMSE 13.9, R² 0.64) | LASSO (44 terms, smallest overfitting gap) | RMSE |
| Public/private | L1 logistic, tied with XGBoost and random forest (test AUC ~0.998) | L1 logistic (odds ratios) | AUC |

- Graduation rate is driven mostly by who enrolls (Pell share, test scores) and school resources (tuition, revenue, faculty pay, housing).
- Public vs. private is identified mostly by funding structure and size. With every financial and price variable removed, the models still reach an AUC of about 0.98.

The full write-up, including leakage decisions, metric choices, important variables and interpretation, is in [`writeup/Messer_DSC531_Modeling_Project.pdf`](writeup/Messer_DSC531_Modeling_Project.pdf).

## Repository contents

| Folder | File | What it is |
|---|---|---|
| `code/` | `DSC531_IPEDS23_models.sas` | The full program. Runs in SAS Studio using `PROC PYTHON`. |
| `writeup/` | `Messer_DSC531_Modeling_Project.pdf` | Project write-up |
| `output/` | `DSC531_IPEDS23_models-log.log` | SAS log from the run, with all printed tables and model results |
| `output/` | `DSC531_IPEDS23_models-results.html` | SAS Results tab with all plots |

## How to run

1. Clone the class data repo ([blumjUNCW/IPEDS23](https://github.com/blumjUNCW/IPEDS23)) into `~/IPEDS23` on SAS Viya.
2. Open `code/DSC531_IPEDS23_models.sas` in SAS Studio. If the data is somewhere else, change the `libname` path at the top.
3. Run the whole program. It takes about 10 to 15 minutes, mostly for model tuning.

Python packages used (all available on the SAS Viya server): pandas, numpy, scikit-learn, xgboost, matplotlib. Every split and model uses `random_state = 42`, so results are reproducible.

## Data

The 13 IPEDS23 tables are merged on `UNITID` with `hd23` as the base (2,424 institutions: 816 public, 1,608 private nonprofit). Part 1 uses the 1,843 schools that report a graduation rate. Part 2 uses all 2,424.
