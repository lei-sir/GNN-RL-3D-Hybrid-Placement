# Experimental Data for GNN-RL-Based 3D Hybrid Placement

This repository provides the experimental data, configuration information, and plotting scripts for the paper:

**A Graph-Neural-Network-Enhanced Reinforcement Learning Framework for 3D Hybrid Placement**

## Repository contents

- `data/raw/`: raw PPO training logs used to generate the training curves.
- `data/processed/`: processed tabular data reported in the manuscript.
- `scripts/`: Python scripts for reproducing the training figures.
- `figures/`: generated figures used in the manuscript.
- `docs/`: description of data fields and experimental settings.

## Benchmark data

The original benchmark designs are from ICCAD 2023 CAD Contest Problem B. Due to redistribution considerations, the raw benchmark files are not included in this repository. Users should obtain the original benchmark data from the official ICCAD CAD Contest website.

## Reproducing training figures

Install the required Python packages:

```bash
pip install -r requirements.txt

Run:
python scripts/plot_training_curves.py

The generated figures will be saved to:
figures/fig07_training_losses.png
figures/fig08_training_objective.png

Data files
data/raw/ppo_update_log_case3_2500.csv

This file contains PPO update-level training logs, including policy loss, value loss, entropy, explained variance, approximate KL divergence, clip fraction, mean return, mean advantage, and penalty statistics.

data/raw/ppo_train_log_case3_2500.csv

This file contains episode-level training logs, including episode return, placement steps, HPWL, Macro-HPWL, best-so-far HPWL, and best-so-far Macro-HPWL.

License

This repository is released for academic and research purposes.
