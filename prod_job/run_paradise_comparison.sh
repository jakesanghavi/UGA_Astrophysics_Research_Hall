#!/bin/bash
#SBATCH --job-name=paradiseComparison
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=32                   # 8 pressures x 4 MPI ranks, all at once
#SBATCH --ntasks-per-node=32
#SBATCH --mem=80G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Paradise et al. (2021) setup: a 1 M_earth planet with pCO2 held at 360 ubar
# and pN2 varied, so only the air changes. pO2 is held at Earth's, as in
# run_scenario2.sh, so the two differ only in whether the planet's mass,
# gravity and size follow the pressure. Writes
# pressure_sweep_n2_pco2_0p36mbar_po2_209p46mbar.json.
# Submit from prod_job/: sbatch run_paradise_comparison.sh

export ATMOS=n2
export MASS=1
export PCO2_MBAR=0.36
export PO2_MBAR=209.46
export YEARS=100

exec bash run_pressure_sweep.sh
