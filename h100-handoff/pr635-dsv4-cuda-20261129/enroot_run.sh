#!/usr/bin/env bash
# Runs one command inside the Ubuntu 24.04 CUDA 13 image (glibc 2.39) on the GPU node this is
# called on, with the working directory kept. Used because this cluster's hosts have glibc 2.35
# and no Singularity/Apptainer (README, "S0 on this cluster"). The guide's scripts run unchanged
# inside it, with CONTAINER unset.
#
#   bash enroot_run.sh <command> [args...]
#
# HOME inside is <E2E>/home (caches stay on <E2E>, never the real home).
# Needs (exported): E2E, RLK, CONDA_ROOT (the conda install whose `conda` setup.sh calls),
# LOCAL_SCRATCH (node-local disk), SLURM_JOB_ID; optional RLK867, IMG_SQSH.
set -euo pipefail
: "${E2E:?}" "${RLK:?}" "${CONDA_ROOT:?}" "${LOCAL_SCRATCH:?}" "${SLURM_JOB_ID:?}"
IMG_SQSH=${IMG_SQSH:-$E2E/enroot/cuda13-u2404-tools.sqsh}
[[ -f $IMG_SQSH ]] || { echo "no $IMG_SQSH: run S0b first" >&2; exit 2; }

L=$LOCAL_SCRATCH/enroot-pr635-$SLURM_JOB_ID
mkdir -p "$L"/{data,run,tmp} "$E2E/home"
export ENROOT_MOUNT_HOME=n ENROOT_DATA_PATH=$L/data ENROOT_RUNTIME_PATH=$L/run \
       ENROOT_TEMP_PATH=$L/tmp
name=pr635
enroot list | grep -qx "$name" || enroot create --name "$name" "$IMG_SQSH" > /dev/null

mounts=(-m "$E2E:$E2E" -m "$RLK:$RLK" -m "$CONDA_ROOT:$CONDA_ROOT")
[[ -n ${RLK867:-} ]] && mounts+=(-m "$RLK867:$RLK867")

# enroot passes the host environment through: drop what would point at host tools or trees.
exec env -u CC -u CXX -u PYTHONPATH -u PYTHONHOME -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  -u CONDA_SHLVL -u LD_LIBRARY_PATH -u LD_PRELOAD -u CUDA_HOME -u CONTAINER \
  -u SINGULARITY_CONTAINER -u TMPDIR \
  PYTHONNOUSERSITE=1 HOME=$E2E/home \
  PATH=$CONDA_ROOT/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  enroot start --rw "${mounts[@]}" "$name" bash -c 'cd "$1" && shift && exec "$@"' _ "$PWD" "$@"
