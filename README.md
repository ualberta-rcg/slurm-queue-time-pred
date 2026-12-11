# Slurm Queue Wait-Time Prediction

> **Fork attribution:** This repository (`ualberta-rcg/slurm-queue-time-pred`) is a fork of [**`mila-iqia/slurm-queue-time-pred`**](https://github.com/mila-iqia/slurm-queue-time-pred), originally created during Bianca Popa's 2022–2023 internship at Mila under the guidance of Guillaume Alain, in collaboration with Pier-Luc St-Onge (Calcul Québec), James Desjardins, and Tyler Collins (SHARCNET) under the Digital Research Alliance of Canada (DRAC). All original research documentation (`docs/`), baseline PyTorch MLP code (`wait_time_prediction/`), and 2021 Cedar/Graham benchmark results belong to the upstream authors (see [Contributors & Citation](#contributors--citation) below).

---

## Why This Fork Exists & The Path We Are Taking

The upstream Mila project demonstrated that ML models trained on Slurm queue-state features dramatically outperform Slurm's own start-time estimator (`squeue %S` / `sbatch --test-only`). However, the original repository was a frozen 2023 offline experiment: it shipped pre-built 2021 CSVs with no live data-collection code, no inference CLI, and Python 3.7-era dependencies.

Meanwhile, multi-cluster job-submission tools (such as `cluv`) and agentic workflows often resort to submitting identical jobs to multiple clusters simultaneously and running `scancel` on the losers. That submit-everywhere-and-cancel pattern inflates queues, distorts backfill scheduling, and skews historical accounting analysis.

**Our goal** is to turn the original research prototype into a practical, **per-cluster, privacy-conscious wait-time predictor** that lets users and submission tools pick *one* cluster before submitting:

1. **Per-cluster models, shared code:** HPC clusters differ sharply in partition topology, preemption, and fairshare weights. Rather than sharing one global model across clusters, each site can run the same lightweight Slurm pipeline to train and refresh its own dated model (`models/<cluster>/<YYYY-MM-DD>/`).
2. **Submission-time replay + continuous live learning:**
   - A 5-minute quantized sweep-line engine (`collect/reconstruct.py`) replays cached historical `sacct` allocations at submission time (preserving `wait == 0` instant starts and pending-cancelled jobs, avoiding noon-only survivorship bias) and optionally enriches historical context from a site's Prometheus/Thanos endpoint.
   - An hourly, low-impact Slurm job (`jobs/capture-hourly.sbatch`) snapshots live queue state, performs multi-day incremental labeling (2 h – 7 d, capturing both starts and pending cancellations), and bakes local rolling wait stats (`rolling_waits.json`) without hammering `slurmdbd`.
   - A weekly Slurm job (`jobs/train-weekly.sbatch`) automatically retrains as live-labeled outcomes accumulate.
3. **User-visible serving & Privacy-Mode resilience:**
   - Prediction (`predict_mvp.py`) **never depends on Thanos or admin-only access**. It uses only what a regular user can see (`sinfo`, `squeue`, `sshare` / `sshare2` fairshare math, optional local MOTD summary, and an optional single `sbatch --test-only` call).
   - Features are explicitly split into **Tier A (Privacy-Mode safe)** — job request shape, walltime bin, `sshare2` `Scaled_LevelFS` / account fairshare, aggregate cluster state, and optional `--test-only` — and **Tier B (queue-visibility)** — nested-partition overlapping competition (`collect/topology.py`), running-job freeing schedules (`1h / 3h / 12h / 24h`), and trailing actual waits. A dedicated Tier-A fallback model is trained alongside the full model so prediction keeps working even if a cluster enables Slurm `PrivateData=jobs`.
4. **Modern tabular modeling & honest uncertainty:**
   - Target `log10(wait_sec + 1)` preserves instant-start jobs.
   - **LightGBM quantile regressors** (`p10 / p50 / p90`) calibrated with **Mondrian Conformalized Quantile Regression (CQR)** (stratified by CPU vs GPU) replace wide global error bars.
   - **Platt-calibrated threshold classifiers** (`P(wait <= 15m)`, `P(wait <= 2h)`, `P(wait <= 24h)`) incorporate censored pending-cancelled jobs as exact negative examples and give multi-cluster rankers clean probabilities.
   - The original PyTorch MLP is retained as an opt-in baseline (`--with-mlp`).

---

## Privacy & Public-Repository Policy

This repository is **public**. By design:

- **No site data is committed to this repository.** Raw accounting caches, replay files, live snapshots, and probe logs stay exclusively on local cluster storage (`SLURMQP_DATA_DIR`, gitignored). Only code, documentation, and trained model artifacts (`models/<cluster>/<YYYY-MM-DD>/`) are committed.
- **No usernames or PII are collected or persisted.** Collection scripts do not query `User`/`UserName` fields (`sacct`, `squeue`, `sshare -l` without `-a`). Accounts are pseudonymized via salted HMAC-SHA256 (`collect/anonymize.py`) whose salt file lives outside the repository (`~/.config/slurm-queue-time-pred/*.salt`, mode `600`). Free-text fields (`JobName`, `WorkDir`, `StdOut`, `SubmitLine`) are never collected; `Reason` is truncated to its code.
- **No hostnames, internal URLs, or personal account names** are hardcoded in the repository. Site-specific configuration lives in a private local file (`~/.config/slurm-queue-time-pred/site.env`, see `jobs/site.env.example`).

---

## Quick Start (Per-Site Deployment)

### 1. Environment (Python ≥ 3.11)

```bash
pip install -e ".[dev]"
```

On Alliance/DRAC clusters, load a Python 3.11+ module, create a virtual environment on `$SCRATCH`, and install from the cluster wheelhouse (`pip install --no-index numpy pandas torch lightgbm scikit-learn scipy pytest`).

### 2. Local Site Configuration (Private, Outside Repo)

```bash
mkdir -p ~/.config/slurm-queue-time-pred
cp jobs/site.env.example ~/.config/slurm-queue-time-pred/site.env
chmod 600 ~/.config/slurm-queue-time-pred/site.env
# Edit site.env to set SLURMQP_CLUSTER, SLURMQP_ACCOUNT, SLURMQP_DATA_DIR, etc.
```

### 3. Collect, Train, and Automate via Slurm

```bash
source ~/.config/slurm-queue-time-pred/site.env

# Initial historical pull (incremental, paced) + replay + live capture
sbatch --account="$SLURMQP_ACCOUNT" jobs/collect.sbatch

# Build replay, enrich (if SLURMQP_THANOS_URL is set), run unit tests, train v2 models
sbatch --account="$SLURMQP_ACCOUNT" jobs/train.sbatch

# Continuous self-resubmitting loops (stop cleanly with `scancel -u "$USER" -n <job-name>`)
sbatch --account="$SLURMQP_ACCOUNT" jobs/capture-hourly.sbatch
sbatch --account="$SLURMQP_ACCOUNT" --begin=now+7days jobs/train-weekly.sbatch
```

### 4. Predict Queue Wait Time

```bash
# From explicit resource flags
python -m slurm_queue_time_pred.predict_mvp \
    --cpus 8 --mem-gb 64 --gpus 4 --timelimit 1-00:00:00 --account def-example

# From an existing #SBATCH script (fast mode skips sbatch --test-only)
python -m slurm_queue_time_pred.predict_mvp --script myjob.sbatch --no-test-only

# Privacy-mode fallback (Tier-A features only, no queue visibility required)
python -m slurm_queue_time_pred.predict_mvp --script myjob.sbatch --privacy-mode
```

Output is structured JSON containing calibrated quantiles (`wait_sec_p10`, `wait_sec_p50`, `wait_sec_p90`), threshold probabilities (`prob_le_15m`, `prob_le_2h`, `prob_le_24h`), optional Slurm `--test-only` estimate, and account `Scaled_LevelFS`.

---

## Original Research Documentation (Upstream Mila Project)

The original 2022–2023 Mila/DRAC study (Cedar & Graham clusters, PyTorch MLP vs Slurm estimator) is preserved intact:

- [Data](docs/0_Data.md)
- [Methods](docs/1_Methods.md)
- [Results](docs/2_Results.md)
- [Training on Past Data](docs/3_Train_on_past_data.md)
- [Feature Exploration](docs/4_Feature_exploration.md)
- [Discussion](docs/5_Discussion.md)

Original experiment runner: `python3 -m slurm_queue_time_pred.wait_time_prediction.run_experiment`.

---

## Contributors & Citation

### Upstream Authors (`mila-iqia/slurm-queue-time-pred`)

The original project was carried out as part of the internship of **Bianca Popa** (École de technologie supérieure, August 29, 2022 – January 27, 2023) at **Mila**, under the guidance of **Guillaume Alain**, in collaboration with **Pier-Luc St-Onge** (Calcul Québec), **James Desjardins**, and **Tyler Collins** (SHARCNET), under the Digital Research Alliance of Canada (DRAC).

```bibtex
@software{Popa_SLURM_queue_time_2023,
  author  = {Popa, Bianca and Alain, Guillaume},
  month   = {1},
  title   = {{SLURM queue time prediction using neural networks}},
  version = {1.0.0},
  year    = {2023}
}
```

### Fork Maintainers

Modernization, live data collection, submission-time replay, LightGBM/CQR/classifier pipeline, and privacy-mode architecture maintained by the University of Alberta Research Computing Group (`ualberta-rcg`).
