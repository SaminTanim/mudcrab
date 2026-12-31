#!/bin/sh
# Builds and runs the engine with the performance experiments on. Arguments go to the engine:
#   ./run-perf.sh --assets /path/to/modern_assets
#
# PLAIN=1             leaves the optional experiments off, to compare. Some changes, such as the
#                     merged distant terrain, are always on; compare with `main` for those.
# FAST_REFLECTIONS=1  also draws water reflections without shadows. That may change how water
#                     looks, so it is off here.
set -eu
cd "$(dirname "$0")"
if [ "${PLAIN:-0}" != 1 ]; then
    export MUDCRAB_EXP_PARALLEL_FINISH=1
    export MUDCRAB_EXP_FRAME_TAIL=1
    export MUDCRAB_EXP_BIND_CACHE=1
    export MUDCRAB_EXP_WATER_SKY_STEP=1
    if [ "${FAST_REFLECTIONS:-0}" = 1 ]; then
        export MUDCRAB_EXP_REFL_NOSHADOW=1
        export MUDCRAB_EXP_REFL_NOPREPASS=1
    fi
fi
exec cargo run --release -p engine --bin engine -- "$@"
