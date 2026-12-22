#!/usr/bin/env bash
# Eksperimen E1, E3, E4 pada ArduCopter SITL (fisika bawaan) atau Gazebo.
# SITL harus sudah jalan: ./scripts/launch_sitl.sh 6 sitl   (atau ... 6 gazebo + gz sim)
#   ./experiments_sitl.sh sitl      -> hasil di results/sitl/
#   ./experiments_sitl.sh gazebo    -> hasil di results/gazebo/
set -euo pipefail
TAG=${1:-sitl}
OUT=results/$TAG
mkdir -p "$OUT"
run() { python3 -u run_swarm.py --backend mavlink --no-land "$@"; }

# E1: semua topologi dengan gain sama
for topo in path ring star ring_chords complete two_clusters; do
  run --topology "$topo" --k 0.25 --duration 60 --log "$OUT/e1_${topo}.csv"
done

# E3: sapuan gain dengan k*lambda_N yang sama untuk cincin (lambda_N=4) dan lengkap (lambda_N=6)
for kl in 0.6 1.2 1.8 2.4; do
  k_ring=$(python3 -c "print(round($kl/4,4))")
  k_comp=$(python3 -c "print(round($kl/6,4))")
  run --topology ring     --k "$k_ring" --duration 45 --log "$OUT/e3_ring_kl${kl}.csv"
  run --topology complete --k "$k_comp" --duration 45 --log "$OUT/e3_complete_kl${kl}.csv"
done

# E4: link putus di udara (t = 3 s) pada topologi dua klaster
run --topology two_clusters --k 0.25 --duration 50 --fail 0-1@3 --log "$OUT/e4_intra_0-1.csv"
run --topology two_clusters --k 0.25 --duration 50 --fail 2-3@3 --log "$OUT/e4_bridge_2-3.csv"
run --topology two_clusters --k 0.25 --duration 50 --fail 2-3@3 --fail 5-0@3 --log "$OUT/e4_both_bridges.csv"

# mendaratkan semua drone
python3 -c "from consensus.backends import MavlinkBackend as M; M(6).land()"
echo "selesai. jalankan: python3 make_figures.py"
