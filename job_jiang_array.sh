#!/bin/bash
#SBATCH --job-name=jiang_cd
#SBATCH --account=open
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --array=0-12
#SBATCH --output=slurm/jiang_%A_%a.out
#SBATCH --error=slurm/jiang_%A_%a.err

# One array task per Jiang Table 1 altitude. All altitudes use identical sim
# parameters (grid, particles, steps) - only the atmosphere changes.
# Adjust --account / --partition to match your allocation.

module load gcc/14.2.0
module load openmpi/4.1.1-pmi2

cd $SLURM_SUBMIT_DIR
source .venv/bin/activate 2>/dev/null || true

# Jiang Table 1 altitudes (km)
ALTS=(110 120 130 140 170 180 190 200 220 240 260 280 300)
ALT=${ALTS[$SLURM_ARRAY_TASK_ID]}

echo "=== Array task $SLURM_ARRAY_TASK_ID -> altitude $ALT km ==="

# make the per-altitude output directory (SPARTA's built-in mkdir can't do nested paths)
mkdir -p dumps/jiang/alt_${ALT}km

# generate this altitude's atmosphere include (per-altitude file, no collision)
python3 tools/load_Jiang_atm.py $ALT

# run the flat-plate sim; -var alt overrides the default in the input script
mpirun -np $SLURM_NTASKS ./sparta -in in.Jiang_Roar -var alt $ALT
rc=$?

echo "=== altitude $ALT km done (sparta exit $rc) ==="
exit $rc
