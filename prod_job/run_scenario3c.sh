#!/bin/bash
#SBATCH --job-name=scenario3c
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=32                   # 8 pressures x 4 MPI ranks, all at once
#SBATCH --ntasks-per-node=32
#SBATCH --mem=80G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Scenario 3c (Cass, 4 Dec): scenario 2 with pCO2 held at 40 mbar instead of
# 0.36. pO2 held at Earth's, N2 scales with planet mass. Writes
# pressure_sweep_n2_pmass_co2pp_pco2_40mbar.json.
# Submit from prod_job/: sbatch run_scenario3c.sh

export ATMOS=n2
export CO2_SCALING=partial_pressure
export PCO2_MBAR=40
export YEARS=100

exec bash run_mass_pressure_sweep.sh
