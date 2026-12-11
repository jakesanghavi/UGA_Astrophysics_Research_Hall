#!/bin/bash
#SBATCH --job-name=yearlyHistory
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=6
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Year-by-year GPP, LAI, temperature and TOA balance from the raw MOST.000NN
# files a sweep left in its run folders. About 3 s per model year per core.
# Writes $OUTPUT and its .png. Resubmitting skips years already in $OUTPUT.
# Submit from prod_job/: sbatch run_yearly_history.sh
#
# RUNS: glob of run folders. The default is the Earth-air mass-scaled
# pressure sweep (run_mass_pressure_sweep.sh). For the fixed-mass pressure
# sweep use custom_earthlike_model_diag_n2_earth_*_P*. EVERY=N reads every
# Nth year (the last year is always read). All four settings can come from
# the environment, e.g. for scenario 3b:
#   RUNS='custom_earthlike_model_diag_n2_earth_pmass_co2pp_pco2_4mbar_m*_P*' \
#   OUTPUT=history_n2_pmass_co2pp_pco2_4mbar.json sbatch run_yearly_history.sh

set -e

module purge
module load GCCcore/11.3.0
module load OpenMPI/4.1.4-GCC-11.3.0
module load Python/3.10.4-GCCcore-11.3.0
module load HDF5/1.12.2-gompi-2022a

source ~/env/exoplasim_16cpu/bin/activate

RUNS=${RUNS:-'custom_earthlike_model_diag_n2_earth_pmass_co2mix_m*_P*'}
OUTPUT=${OUTPUT:-history_n2_pmass_co2mix.json}
EVERY=${EVERY:-1}
WINDOW=${WINDOW:-20}

python yearly_history.py "$RUNS" --output "$OUTPUT" --every "$EVERY" \
    --window "$WINDOW" --workers "${SLURM_NTASKS:-6}"
