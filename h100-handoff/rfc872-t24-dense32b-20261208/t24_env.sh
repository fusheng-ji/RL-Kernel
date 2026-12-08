# shellcheck shell=bash
# Settings shared by the t24_*.sh scripts. Source it; do not run it.
# Set AREAL_BUNDLE, T24_BUNDLE_SCRIPTS and T24_OUT (README step 0). Same bundle as the task 22 A/B.
: "${AREAL_BUNDLE:?set AREAL_BUNDLE to the AReaL bundle of the task 22 A/B}"
: "${T24_BUNDLE_SCRIPTS:?set T24_BUNDLE_SCRIPTS to the bundle directory holding cluster_env.sh}"
: "${T24_OUT:?set T24_OUT to a new output root on the shared filesystem}"
T24_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T24_TREE=$(cd "$T24_HERE/../.." && pwd)   # the checkout of this handoff branch
export AREAL_BUNDLE T24_BUNDLE_SCRIPTS T24_OUT T24_HERE T24_TREE
mkdir -p "$T24_OUT"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$T24_OUT/t24.log" >&2; }
nodes_of() { scontrol show hostnames "$(squeue -h -j "$1" -o '%N')"; }
