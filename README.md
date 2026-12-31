# Code: When Feedback Lags

This code fits the active-inference model of the article *When Feedback Lags: An Active-Inference Model of Decision-Making in Remote Car Following*. It reproduces:

- the fitted models: the reference model, five-fold cross-validation, ablations, sensitivity settings and parameter recovery;
- Tables 1–3;
- the values plotted in Figures 2–5;
- the other numbers reported in the Results.

The scripts that draw the figures are not included. The figures were drawn from the result tables.

## Setup

1. Install Python 3.12 and the packages in `code/requirements.txt`. The published results were produced with Python 3.12.3 and the package versions listed there. Everything runs on the CPU.

   ```bash
   pip install -r code/requirements.txt
   ```

2. Download the data from Dryad (https://doi.org/10.5061/dryad.15dv41pd7) and unzip them so that `data/` is next to `code/`:

   ```text
   <folder>/            (this repository)
   ├── code/
   └── data/
       ├── folds.csv
       └── drives/      (99 .npz files)
   ```

   The data format is described in the README of the data and in `core.load_all`.

## Running

```bash
bash code/run_all.sh         # trains one model at a time
JOBS=4 bash code/run_all.sh  # trains four models at a time, 2 threads each
```

- **Run time.** About 15 h on one CPU core. Almost all of it is step s2b: 61 training runs of 5–21 min each.
- **Results.** Result tables go to `<folder>/outputs/`. Fitted models and logs go to `<folder>/runs/`.
- **Single steps.** Each step can be run on its own from the `code/` folder, for example `python s4_reference.py`. Later steps read the models that earlier steps wrote, so run the steps in the order of `run_all.sh`.
- **Options.** These environment variables change the defaults:
  - `AIF_OUT`: where result tables are written;
  - `AIF_RUNS`: where models and logs are written;
  - `AIF_DATA`: the folder with the drive files (`folds.csv` is always read from `<folder>/data/`);
  - `PYTHON`: the Python interpreter (default `python3`).

## Agreement with the published results

`run_all.sh` sets single-threaded BLAS and two PyTorch threads, as used for the published results. Set the same variables (see `run_all.sh`) when you run steps on their own.

The checks below were made before the last revision of the article, which corrected the heading signal in the data and the parameter recovery (s5, s5b). The code of all other steps is unchanged.

- **Training (s2b, s5).** Training uses PyTorch in float32 and is not bitwise repeatable: repeated runs differ in the last digits, also with the original code.
  - We retrained the reference model, three fold-1 models and one parameter-recovery run.
  - The retrained models differed from the published ones by at most 0.05% in their parameters.
  - With the retrained models in place of the published ones, Tables 1–3, the plotted values and the sensitivity results changed by at most 10⁻⁴, below the precision reported.
- **Analysis steps.** Run on the published fitted models, steps s3, s3c, s3d, s4, s5b, s5c, s6 and s7 reproduced the published result files exactly on our machine. Steps s1 and s4b reproduced the numbers reported in the article.
- **s2a and s3b.** These two steps also matched exactly for the folds we checked.
- **Full rerun.** A full rerun should therefore match the published numbers to about 10⁻⁴, not bit for bit.

## Steps

Section numbers refer to the article: 3.1 Model fitting and validation, 3.2 Observation contributions, 3.3 Mechanisms behind driving behavior. All outputs are written to `outputs/` unless a `runs/` path is given.

| Step | Computes | Output | Article |
|---|---|---|---|
| `s1_behavior.py` | Behavior under low versus high latency; serial dependence of the commands (data only, no model) | `behavior_latency_blocks.csv`, `behavior_summary.json` | 3.3 |
| `s2a_fold_setup.py 0 1 2 3 4 5` | For each fold, fitted on its training participants: observation bins, contexts, action modes, latency forward model and inferred latency, habit counts. Fold 0 is the reference model (all 30 participants); folds 1–5 are the cross-validation folds. | `runs/fold<k>/setup.pkl` | |
| `s2b_train.py FOLD VARIANT [setting]` | Trains one model and runs it on all drives. There are 61 runs: the reference model, and in each of folds 1–5 the full model, its four ablations (`nohabit`, `nolat`, `noprag`, `noepi`) and seven sensitivity settings. | `runs/fold<k>/<variant>/` | |
| `s3b_fixed_perception_ablation.py FOLD`, then `s3c_fixed_perception_summary.py` | Ablations with the perceptual model held fixed | `cv_fixed_perception.csv` | 3.1 |
| `s3_evaluate_cv.py` | Table 1; calibration, occupancy, ablations and parameters across folds; latency estimate; human braking | `cv_model_comparison.csv`, `cv_contrasts_vs_full.csv`, `cv_folds.csv`, `cv_latency.csv`, `cv_braking_events.csv`, `cv_summary.json` | Table 1, 3.1, 3.3 |
| `s3d_free_running.py` | Posterior-predictive checks; braking of the model in free-running simulation | `cv_braking_freerun.csv`, `cv_freerun_summary.json` | 3.1, 3.3 |
| `s4_reference.py` | Reference model: Tables 2 and 3, values plotted in Figures 2–5, preferences, context use, inferred latency by condition and its relation to behavior | `ref_*.csv` (7 files), `ref_summary.json` | Tables 2–3, Figures 2–5, 3.2, 3.3 |
| `s4b_occupancy_vs_dynamics.py` | Effect of latency on context dynamics versus context occupancy | `occupancy_vs_dynamics.json` | 3.3 |
| `s5_recovery.py 1`, `s5_recovery.py 2`, then `s5b_recovery_summary.py` | Parameter and latency recovery on synthetic drives (two seeds): correlation, MAE and RMSE after aligning the recovered context states with the generating ones | `recovery_summary.csv`, `recovery_latency.csv` | 3.1 |
| `s5c_cluster_recovery.py` | Recovery of the context and action-mode clustering | `cluster_recovery.json` | 3.1 |
| `s6_sensitivity.py` | Sensitivity settings: 10 or 30 contexts (default 20), 5 or 9 bins (default 7), 10 or 20 action modes (default 15), and a joint ego-speed × inverse-TTC channel | `sens_settings.csv` | Methods |
| `s7_extra_numbers.py` | Action prediction and policy entropy under low versus high latency; context belief versus k-means assignment; mutual information between the channels | `extra_numbers.json` | 3.2, 3.3, Methods |

## Files

| File | Content |
|---|---|
| `core.py` | The model: data loading, folds, the causal latency filter, the habit prior, parameter learning and the forward pass |
| `base_model.py` | The parts of the model's original implementation that are reused unchanged: observation bins, context k-means, action-mode GMM, count-based initialization and initial preferences. The header lists the source of each definition. |
| `s1_behavior.py` … `s7_extra_numbers.py` | The steps above |
| `run_all.sh` | Runs all steps in order |
| `requirements.txt` | Python packages, with the versions used for the published results |

If you use this code, please cite the article.
