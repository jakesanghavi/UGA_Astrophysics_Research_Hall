#!/bin/bash
#SBATCH --job-name=scenario2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=24                   # 6 pressures x 4 MPI ranks, all at once
#SBATCH --ntasks-per-node=24
#SBATCH --mem=60G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Scenario 2 (Cass, 4 Dec): pCO2 held at 360 ubar by the carbonate-silicate
# cycle, pO2 held at Earth's, N2 scales with planet mass. Each pressure sets
# the planet as in run_mass_pressure_sweep.sh. Writes
# pressure_sweep_n2_pmass_co2pp_pco2_0p36mbar.json.
# Submit from prod_job/: sbatch run_scenario2.sh

export ATMOS=n2
export CO2_SCALING=partial_pressure
export PCO2_MBAR=0.36
export YEARS=100

exec bash run_mass_pressure_sweep.sh
