# Konsensus Formasi Swarm Drone dengan Nilai Eigen Laplacian

Kode pendukung makalah IF2123 Aljabar Linier dan Geometri.
Firmware: **ArduPilot ArduCopter (SITL)**, simulator 3D: **Gazebo Harmonic** + plugin `ardupilot_gazebo`.

```
consensus/graph.py       topologi, Laplacian, dekomposisi eigen, prediksi laju konvergensi
consensus/controller.py  hukum kendali v = -k L (P - R), metrik delta, fit laju (least squares)
consensus/backends.py    SimBackend (model numerik) dan MavlinkBackend (ArduPilot via pymavlink)
consensus/analysis.py    baca log, hitung delta(t), laju, waktu konvergensi, rebound
run_swarm.py             menjalankan satu eksperimen, menulis log CSV + JSON
identify_tau.py          identifikasi tau dan delay loop kecepatan GUIDED
experiments_numeric.py   eksperimen E1-E4 dengan model numerik
experiments_sitl.sh      eksperimen yang sama di ArduPilot SITL / Gazebo
make_figures.py          semua gambar & tabel makalah dari folder results/
scripts/launch_sitl.sh   menyalakan N instans ArduCopter SITL
gazebo/make_world.py     membuat dunia Gazebo berisi N drone dengan port FDM berbeda
```

## 1. Instalasi (Ubuntu 22.04 / 24.04)

```bash
# ArduPilot
cd ~ && git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git
cd ardupilot && Tools/environment_install/install-prereqs-ubuntu.sh -y && . ~/.profile
./waf configure --board sitl && ./waf copter

# Gazebo Harmonic (ikuti https://gazebosim.org/docs/harmonic/install_ubuntu)
sudo apt install gz-harmonic

# Plugin ArduPilot untuk Gazebo
sudo apt install libgz-sim8-dev rapidjson-dev libopencv-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev gstreamer1.0-plugins-bad gstreamer1.0-libav gstreamer1.0-gl
cd ~ && git clone https://github.com/ArduPilot/ardupilot_gazebo && cd ardupilot_gazebo
mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo && make -j4
echo 'export GZ_SIM_SYSTEM_PLUGIN_PATH=$HOME/ardupilot_gazebo/build:$GZ_SIM_SYSTEM_PLUGIN_PATH' >> ~/.bashrc
echo 'export GZ_SIM_RESOURCE_PATH=$HOME/ardupilot_gazebo/models:$HOME/ardupilot_gazebo/worlds:$GZ_SIM_RESOURCE_PATH' >> ~/.bashrc

# Python
pip install numpy scipy matplotlib pymavlink
```

## 2. Uji cepat tanpa simulator

```bash
python3 run_swarm.py --backend sim --topology ring --k 0.3 --log logs/sim_ring.csv
python3 experiments_numeric.py && python3 make_figures.py
```

## 3. Menjalankan swarm di Gazebo + ArduPilot

### 3.0 Persiapan (sekali per sesi)

```bash
# Pastikan tidak ada sisa simulasi sebelumnya (port 5760.. dan 9002.. harus bebas)
pkill -9 -f '[g]z sim'; pkill -9 -x arducopter

# Laptop: pakai profil daya performance. Di mode power-saver Gazebo jauh lebih lambat.
powerprofilesctl set performance      # kembalikan nanti: powerprofilesctl set power-saver
```

### 3.1 Terminal 1: dunia Gazebo dengan 6 drone

```bash
python3 gazebo/make_world.py --n 6 --models ~/ardupilot_gazebo/models
export GZ_SIM_SYSTEM_PLUGIN_PATH=$HOME/ardupilot_gazebo/build:$GZ_SIM_SYSTEM_PLUGIN_PATH
export GZ_SIM_RESOURCE_PATH=$PWD/gazebo/generated/models:$HOME/ardupilot_gazebo/models:$GZ_SIM_RESOURCE_PATH
gz sim -v3 -r gazebo/generated/swarm.sdf      # tambahkan -s untuk tanpa GUI
```

### 3.2 Terminal 2: 6 instans ArduCopter (port FDM 9002, 9012, ..., 9052)

```bash
./scripts/launch_sitl.sh 6 gazebo
```

Instans siap kalau keenam port MAVLink sudah terbuka:
```bash
ss -ltn | grep -E ':(5760|5770|5780|5790|5800|5810)\b'     # harus 6 baris
```

### 3.3 Terminal 3: satu percobaan (cocok untuk video/tangkapan layar Gazebo)

```bash
python3 run_swarm.py --backend mavlink --topology ring --k 0.3 --duration 40 --log logs/gz_ring.csv
```

Urutannya: terhubung ke 6 drone, GUIDED, arm, takeoff, menuju posisi awal acak,
lalu konsensus selama `--duration` detik **waktu simulasi**. Setelah itu drone mendarat
(LAND), kecuali dengan `--no-land`. Contoh keluaran yang sehat:

```
[drone 0] armed ... [drone 5] armed
menuju posisi awal eksperimen ...
t=   0.0s  delta= 27.611 m
t=  10.7s  delta=  0.552 m
t=  21.8s  delta=  0.010 m
selesai, log: logs/gz_ring.csv
```

Pesan `PreArm: Gyros inconsistent` atau `GPS 1 still configuring` di awal itu normal.
Skrip terus mencoba arm sampai 120 detik waktu simulasi.

### 3.4 Semua eksperimen (E1, E3, E4)

```bash
python3 identify_tau.py --backend mavlink --n 6 --drone 0 --out results/tau_gazebo.json
./experiments_sitl.sh gazebo        # semua topologi + skenario link putus -> results/gazebo/
python3 make_figures.py
```

### 3.5 Tanpa Gazebo (lebih ringan, fisika bawaan SITL)

Lewati terminal 1, lalu ganti `gazebo` dengan `sitl`:
```bash
./scripts/launch_sitl.sh 6 sitl
./experiments_sitl.sh sitl          # -> results/sitl/
```

### 3.6 Menghentikan

Ctrl+C di terminal 1 dan 2. Kalau masih ada sisa proses: `pkill -9 -f '[g]z sim'; pkill -9 -x arducopter`.

## 4. Catatan

- Kendali dihitung di satu proses, tetapi tiap drone hanya memakai posisi tetangganya
  (baris ke-i matriks ketetanggaan), sehingga hukumnya tetap terdistribusi.
- Semua posisi diubah ke kerangka bersama utara-timur-atas dari `GLOBAL_POSITION_INT`.
  Di mode Gazebo semua instans memakai home yang sama, jadi posisi di dunia Gazebo langsung menjadi offset.
- **Waktu simulasi, bukan jam dinding.** Dengan 6 drone lock-step, Gazebo bisa jauh lebih
  lambat dari waktu nyata. Contoh terukur di laptop 16 thread (mode performance, dengan GUI):
  sekitar 0,1x, sehingga demo 40 detik makan sekitar 7-10 menit. `MavlinkBackend` memakai
  `time_boot_ms` drone 0 sebagai jam untuk durasi eksperimen, jeda perintah kecepatan, dan
  semua batas tunggu, jadi hasilnya tetap benar walaupun simulasi lambat. Untuk melihat
  kecepatan Gazebo: `gz topic -e -n 1 -t /stats | grep real_time_factor`.
- Kalau `arm` gagal, baca pesan `PreArm:`/`Arm:` yang dicetak `run_swarm.py`.
  Yang paling sering terjadi: EKF/GPS belum siap, atau sisa instans SITL lama masih memakai port yang sama.
- Kalau Gazebo terlalu lambat: jalankan tanpa GUI (`gz sim -s ...`), kurangi drone dengan `--n 4`
  (topologi `two_clusters` butuh 6 drone), atau pakai mode `sitl` tanpa Gazebo.
