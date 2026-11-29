#!/usr/bin/env bash
# Runs one command inside the Ubuntu 24.04 CUDA 13 image (glibc 2.39) on the GPU node this is
# called on, with the working directory kept. Used because this cluster's hosts have glibc 2.35
# and no Singularity/Apptainer (README, "S0 on this cluster"). The guide's scripts run unchanged
# inside it, with CONTAINER unset.
#
#   bash enroot_run.sh <command> [args...]
#
# HOME inside is <E2E>/home (caches stay on <E2E>, never the real home). The caller's environment
# (for example LORA_E2E_ROOT=..., LAYERS=..., N_GPUS=... in front of the call) is carried into the
# container, except variables that point at host tools or trees (list below).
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

# The environment inside the container. On this cluster enroot passes no host variable into the
# container, and the image's /etc/environment sets PATH and LD_LIBRARY_PATH (2026-11-29 S0b: first
# `need conda (or mamba) on PATH`, then LORA_E2E_ROOT/HOME unset, so setup.sh wrote its env into the
# container's own filesystem). So the caller's environment is written to a file on <E2E> (mounted)
# and sourced inside, minus what would point at host tools or trees; then PATH, HOME and
# PYTHONNOUSERSITE are set. LD_LIBRARY_PATH and the NVIDIA_* variables inside stay the image's own
# (image directories only), as in the guide's own container route.
cpath=$CONDA_ROOT/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
skip='^(PATH|LD_LIBRARY_PATH|LD_PRELOAD|PYTHONPATH|PYTHONHOME|PYTHONSTARTUP|PYTHONUSERBASE|CONDA_.*|_CE_.*|MAMBA_.*|CUDA_HOME|CUDA_PATH|CC|CXX|CPATH|LIBRARY_PATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|PKG_CONFIG_PATH|TMPDIR|TMP|TEMP|CONTAINER|SINGULARITY_.*|APPTAINER_.*|HOME|PWD|OLDPWD|SHLVL|_|SHELL|ENROOT_.*|NVIDIA_.*|XDG_.*|MODULEPATH|MODULESHOME|LOADEDMODULES|_LMFILES_|LMOD_.*|__LMOD_.*|MANPATH|INFOPATH|SSH_.*|DISPLAY|PS1|PROMPT_COMMAND|LS_COLORS|BASH_ENV|ENV)$'
envdir=$E2E/home/.enroot_run
mkdir -p "$envdir"
envf=$(mktemp "$envdir/env.$SLURM_JOB_ID.XXXXXX")
while IFS= read -r -d '' kv; do
  k=${kv%%=*}
  [[ $k =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
  [[ $k =~ $skip ]] && continue
  printf 'export %s=%q\n' "$k" "${kv#*=}"
done < <(env -0) > "$envf"
printf 'export PATH=%q HOME=%q PYTHONNOUSERSITE=1\nunset CONTAINER PYTHONPATH CUDA_HOME TMPDIR\n' \
  "$cpath" "$E2E/home" >> "$envf"

# (The PATH given to env here only finds enroot on the host.)
exec env -u CC -u CXX -u PYTHONPATH -u PYTHONHOME -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  -u CONDA_SHLVL -u LD_LIBRARY_PATH -u LD_PRELOAD -u CUDA_HOME -u CONTAINER \
  -u SINGULARITY_CONTAINER -u TMPDIR \
  PYTHONNOUSERSITE=1 HOME=$E2E/home \
  PATH=$CONDA_ROOT/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  enroot start --rw "${mounts[@]}" "$name" \
  bash -c '. "$2" && rm -f "$2" && cd "$1" && shift 2 && exec "$@"' _ "$PWD" "$envf" "$@"
