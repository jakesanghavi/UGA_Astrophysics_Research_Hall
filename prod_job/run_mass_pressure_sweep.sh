#!/bin/bash
#SBATCH --job-name=massPressureSweep
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=24                   # 6 points x 4 MPI ranks at once
#SBATCH --ntasks-per-node=24
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --mail-user=js42202@uga.edu
#SBATCH --mail-type=END,FAIL

# Each surface pressure sets the planet: the pressure is inverted through the
# mass-scaled relation to a planet mass, and that planet (its gravity, radius,
# land area and air) is run. Writes
# pressure_sweep_<atmos>_pmass_<co2>[_pco2_<x>mbar][_po2_<x>mbar][_xfe<X_FE>].json;
# plot it with
#   python plot_pressure_sweep.py pressure_sweep_n2_pmass_co2mix.json
# Submit from prod_job/: sbatch run_mass_pressure_sweep.sh
#
# ATMOS: n2 (Earth air), co2 (Venus mix) or mars (Mars mix); see
# ATMOSPHERES.md. PHYSICS empty uses the mix's default (earth for n2, other
# for co2 and mars). X_FE empty is Earth-like iron (0.35); 0.25 is Mars-like.
# CO2_SCALING: mixing_ratio, partial_pressure or surface_area, as in
# RUN_CONFIGS. partial_pressure holds pCO2 and pO2, so it only works for
# N2-dominated air (n2); the run stops otherwise.
#
# EXTEND=1 continues the finished points of that JSON from their last restart
# file for YEARS more years, into <stem>_<total>yr.json:
#   EXTEND=1 sbatch run_scenario3b.sh      (100 more years after 100)
# RESTART_DIR: where the old run folders are, if not prod_job/.

set -e

module purge
module load GCCcore/11.3.0
module load OpenMPI/4.1.4-GCC-11.3.0
module load Python/3.10.4-GCCcore-11.3.0
module load HDF5/1.12.2-gompi-2022a

source ~/env/exoplasim_16cpu/bin/activate

# Settings. Each can also come from the environment, so the run_scenario*.sh
# wrappers can set them without editing this file.
ATMOS=${ATMOS:-n2}
PHYSICS=${PHYSICS:-}
X_FE=${X_FE:-}
CO2_SCALING=${CO2_SCALING:-mixing_ratio}
# 1 M_earth partial pressures [mbar]; empty = preset. With
# CO2_SCALING=partial_pressure both are held at every mass.
PCO2_MBAR=${PCO2_MBAR:-}
PO2_MBAR=${PO2_MBAR:-}
YEARS=${YEARS:-120}
PRESSURES=${PRESSURES:-0.5,0.75,1,1.25,1.5,1.75,2,3,5,7,9}
EXTEND=${EXTEND:-}
RESTART_DIR=${RESTART_DIR:-}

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
if [ -n "$PCO2_MBAR" ]; then
    EXTRA+=(--pco2-mbar "$PCO2_MBAR")
fi
if [ -n "$PO2_MBAR" ]; then
    EXTRA+=(--po2-mbar "$PO2_MBAR")
fi
if [ -n "$EXTEND" ]; then
    EXTRA+=(--extend)
fi
if [ -n "$RESTART_DIR" ]; then
    EXTRA+=(--restart-dir "$RESTART_DIR")
fi

# Print the pressure -> mass -> radius table into the log before running.
python run_mass_pressure_sweep.py --atmos "$ATMOS" --pressures "$PRESSURES" \
    --co2-scaling "$CO2_SCALING" --years "$YEARS" --dry-run "${EXTRA[@]}"

# Run once, not under srun (see run_job.sh). --max-minutes 0: no per-point
# cap; SLURM's --time is the limit for the whole job.
python run_mass_pressure_sweep.py --atmos "$ATMOS" --pressures "$PRESSURES" \
    --co2-scaling "$CO2_SCALING" --years "$YEARS" --max-minutes 0 "${EXTRA[@]}"
