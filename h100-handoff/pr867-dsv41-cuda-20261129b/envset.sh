# Source inside the container (the #635 handoff's enroot_run.sh): the #635 round's RL-Kernel env,
# set up the way its run.sh (use_rlk_env) does, with this tree first on PYTHONPATH (enroot_run.sh
# unsets the host's PYTHONPATH). Needs E2E and RLK867 exported on the host.
: "${E2E:?}" "${RLK867:?}"
export CUDA_HOME=${SYSTEM_CUDA_HOME:-$E2E/envs/cuda130-home} RL_KERNEL_REQUIRE_EXT=1
export PATH=$CUDA_HOME/bin:$E2E/envs/rlk/bin:$PATH
export LD_LIBRARY_PATH=$E2E/envs/rlk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$RLK867
if [[ -d $E2E/models/DeepSeek-V4.1-Flash-meta ]]; then
  export DSV41_META=${DSV41_META:-$E2E/models/DeepSeek-V4.1-Flash-meta}
fi
