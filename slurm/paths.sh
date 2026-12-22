# Sourced by the launchers and every job. A cluster's own paths go in slurm/site.env, which
# git ignores, written so an exported value still wins:
#   : "${ASR_ROOT:=/shared/formosan_asr}"
#   : "${ASR_SCRATCH:=/scratch/$USER/formosan_asr}"
SITE_ENV="$(dirname "${BASH_SOURCE[0]}")/site.env"
if [ -f "$SITE_ENV" ]; then source "$SITE_ENV"; fi
export ASR_ROOT="${ASR_ROOT:?set ASR_ROOT, the folder build_data.sh writes to (see slurm/paths.sh)}"
export ASR_SCRATCH="${ASR_SCRATCH:?set ASR_SCRATCH, the folder for runs and logs (see slurm/paths.sh)}"
export DATA_VERSION="${DATA_VERSION:-v1}"
export DATA="$ASR_ROOT/data/$DATA_VERSION"
