#!/usr/bin/env bash
# Menjalankan N instans ArduCopter SITL sekaligus.
#
#   ./scripts/launch_sitl.sh 6 gazebo   # pakai fisika Gazebo (jalankan gz sim dulu, lihat README)
#   ./scripts/launch_sitl.sh 6 sitl     # pakai fisika bawaan SITL (ringan, tanpa Gazebo)
#
# Instans ke-i:
#   - MAVLink SERIAL0 : tcp 5760 + 10*i   (dipakai run_swarm.py)
#   - port FDM Gazebo : udp 9002 + 10*i   (harus sama dengan fdm_port_in model iris_i)
#   - SYSID_THISMAV   : i + 1
set -euo pipefail

N=${1:-6}
MODE=${2:-gazebo}
ARDUPILOT_DIR=${ARDUPILOT_DIR:-$HOME/ardupilot}
SIM_VEHICLE="$ARDUPILOT_DIR/Tools/autotest/sim_vehicle.py"
LOGDIR=${LOGDIR:-$PWD/sitl_logs}
# Lokasi home bersama. Untuk mode gazebo semua instans memakai home yang SAMA;
# posisi tiap drone di dunia Gazebo menjadi offset dari home ini.
LAT0=${LAT0:--6.8915}     # sekitar ITB Ganesha
LON0=${LON0:-107.6107}
ALT0=${ALT0:-770}

mkdir -p "$LOGDIR"
pids=()
cleanup() { echo "menghentikan SITL ..."; kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup INT TERM EXIT

for ((i = 0; i < N; i++)); do
  if [[ "$MODE" == "gazebo" ]]; then
    FRAME_ARGS=(-f gazebo-iris --model JSON)
    LOC="$LAT0,$LON0,$ALT0,0"
  else
    FRAME_ARGS=(-f quad)
    # tiap drone diberi home berbeda 4 m ke arah timur supaya tidak berimpit
    LON_I=$(python3 -c "import math;print($LON0 + math.degrees(4.0*$i/(6378137*math.cos(math.radians($LAT0)))))")
    LOC="$LAT0,$LON_I,$ALT0,0"
  fi
  mkdir -p "$LOGDIR/drone$i"
  (cd "$LOGDIR/drone$i" && \
   python3 "$SIM_VEHICLE" -v ArduCopter "${FRAME_ARGS[@]}" -I "$i" --sysid $((i + 1)) \
     --custom-location="$LOC" --no-mavproxy --no-rebuild -w \
     > "$LOGDIR/drone$i/sitl.out" 2>&1) &
  pids+=($!)
  echo "drone $i: tcp:127.0.0.1:$((5760 + 10 * i))  (log: $LOGDIR/drone$i/sitl.out)"
  sleep 2
done

echo "Semua instans berjalan. Jalankan run_swarm.py --backend mavlink di terminal lain."
echo "Tekan Ctrl+C untuk menghentikan."
wait
