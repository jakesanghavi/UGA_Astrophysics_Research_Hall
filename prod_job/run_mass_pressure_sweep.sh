#!/bin/bash
#SBATCH --job-name=massPressureSweep
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=24                   # 6 pressures x 4 MPI ranks, all at once
#SBATCH --ntasks-per-node=24
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Each surface pressure sets the planet: the pressure is inverted through the
# mass-scaled relation to a planet mass, and that planet (its gravity, radius,
# land area and air) is run. Writes pressure_sweep_<atmos>_pmass_<co2>[_xfe<X_FE>].json;
# plot it with
#   python plot_pressure_sweep.py pressure_sweep_n2_pmass_co2mix.json
# Submit from prod_job/: sbatch run_mass_pressure_sweep.sh
#
# ATMOS: n2 (Earth air) or mars (95% CO2). PHYSICS empty uses the mix's
# default (earth for n2, other for mars). X_FE empty is Earth-like iron
# (0.35); 0.25 is Mars-like. CO2_SCALING: mixing_ratio, partial_pressure or
# surface_area, as in RUN_CONFIGS.

set -e

module purge
module load GCCcore/11.3.0
module load OpenMPI/4.1.4-GCC-11.3.0
module load Python/3.10.4-GCCcore-11.3.0
module load HDF5/1.12.2-gompi-2022a

source ~/env/exoplasim_16cpu/bin/activate

ATMOS=n2
PHYSICS=
X_FE=
CO2_SCALING=mixing_ratio
YEARS=30
PRESSURES=0.5,1,3,5,7,9

export EXOPLASIM_NCPUS=4
CORES=${SLURM_NTASKS:-24}
export EXOPLASIM_WORKERS=$(( CORES / EXOPLASIM_NCPUS ))

EXTRA=()
if [ -n "$PHYSICS" ]; then
    EXTRA+=(--physics "$PHYSICS")
fi
if [ -n "$X_FE" ]; then
    EXTRA+=(--x-fe "$X_FE")
fi

# Print the pressure -> mass -> radius table into the log before running.
python run_mass_pressure_sweep.py --atmos "$ATMOS" --pressures "$PRESSURES" \
    --co2-scaling "$CO2_SCALING" --dry-run "${EXTRA[@]}"

# Run once, not under srun (see run_job.sh). --max-minutes 0: no per-point
# cap; SLURM's --time is the limit for the whole job.
python run_mass_pressure_sweep.py --atmos "$ATMOS" --pressures "$PRESSURES" \
    --co2-scaling "$CO2_SCALING" --years "$YEARS" --max-minutes 0 "${EXTRA[@]}"
