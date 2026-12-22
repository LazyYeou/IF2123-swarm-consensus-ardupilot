"""Backend kendaraan.

SimBackend     : model numerik ringan (tanpa ArduPilot) untuk uji cepat & sapuan parameter.
MavlinkBackend : N instans ArduCopter SITL (dengan/ tanpa Gazebo) lewat pymavlink.

Konvensi koordinat bersama: x = utara, y = timur, z = atas (meter),
relatif terhadap titik referensi lintang/bujur yang sama untuk semua drone.
"""
from __future__ import annotations

import math
import time

import numpy as np


class SimBackend:
    """Drone sebagai titik massa dengan loop kecepatan orde-1 (meniru mode GUIDED).

    v' = (v_cmd - v) / tau,  |a| <= amax,  posisi terukur = p + noise GPS.
    """

    def __init__(self, p0: np.ndarray, tau: float = 0.5, amax: float = 2.5,
                 gps_sigma: float = 0.05, cmd_delay: float = 0.1, seed: int = 0,
                 dt: float = 0.01):
        self.p = np.asarray(p0, float).copy()
        self.v = np.zeros_like(self.p)
        self.tau, self.amax, self.sigma, self.dt = tau, amax, gps_sigma, dt
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self._delay_steps = max(0, int(round(cmd_delay / dt)))
        self._queue = [np.zeros_like(self.p)] * (self._delay_steps + 1)

    def now(self) -> float:
        return self.t

    def positions(self) -> np.ndarray:
        return self.p + self.rng.normal(0, self.sigma, self.p.shape)

    def velocities(self) -> np.ndarray:
        return self.v.copy()

    def send_velocity(self, vcmd: np.ndarray, hold: float):
        n = max(1, int(round(hold / self.dt)))
        for _ in range(n):
            self._queue.append(np.asarray(vcmd, float))
            u = self._queue.pop(0)
            if self.tau <= self.dt:          # tanpa lag: kecepatan langsung mengikuti perintah
                self.v = u.copy()
                self.p += self.v * self.dt
                self.t += self.dt
                continue
            acc = (u - self.v) / self.tau
            na = np.linalg.norm(acc, axis=1, keepdims=True)
            acc = acc * np.minimum(1.0, self.amax / np.maximum(na, 1e-9))
            self.v += acc * self.dt
            self.p += self.v * self.dt
            self.t += self.dt

    def land(self):
        pass


# ---------------------------------------------------------------------------
# ArduPilot lewat MAVLink
# ---------------------------------------------------------------------------

EARTH_R = 6378137.0


class MavlinkBackend:
    """Satu koneksi pymavlink per instans SITL.

    Instans ke-i dijalankan dengan `sim_vehicle.py -I i` sehingga port TCP
    SERIAL0-nya 5760 + 10*i. Lihat scripts/launch_sitl.sh.
    """

    def __init__(self, n: int, base_port: int = 5760, host: str = "127.0.0.1",
                 rate_hz: float = 10.0, ref=(-6.8915, 107.6107, 770.0)):
        from pymavlink import mavutil  # impor di sini supaya SimBackend tak butuh pymavlink
        self.mavutil = mavutil
        self.n = n
        self.rate_hz = rate_hz
        self.conns = []
        for i in range(n):
            url = f"tcp:{host}:{base_port + 10 * i}"
            print(f"[drone {i}] menghubungkan {url} ...")
            c = mavutil.mavlink_connection(url, source_system=250 + i, autoreconnect=True)
            c.wait_heartbeat(timeout=60)
            print(f"[drone {i}] heartbeat sysid={c.target_system}")
            self.conns.append(c)
        self._pos = np.full((n, 3), np.nan)
        self._vel = np.zeros((n, 3))
        self._tsim = None       # waktu simulasi terakhir (drone 0), detik
        self._seen_text = set()
        self.ref = tuple(ref)   # (lat0, lon0, alt0) titik asal kerangka bersama = home di launch_sitl.sh
        for c in self.conns:
            # GLOBAL_POSITION_INT juga menjadi jam simulasi, jadi kirim lebih cepat dari
            # laju kendali supaya jeda 1/rate_hz tidak terkuantisasi menjadi 2 pesan.
            self._set_interval(c, 33, max(50.0, 5 * rate_hz))

    # -- utilitas -----------------------------------------------------------
    def _set_interval(self, c, msg_id: int, hz: float):
        c.mav.command_long_send(c.target_system, c.target_component,
                                self.mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, 1e6 / hz, 0, 0, 0, 0, 0)

    def now(self) -> float:
        """Waktu simulasi [s] dari time_boot_ms drone 0.

        Gazebo bisa berjalan jauh lebih lambat dari waktu nyata (lock-step dengan
        semua instans SITL), jadi waktu eksperimen harus diukur dengan jam simulasi,
        bukan jam dinding. Sebelum ada data posisi, dipakai jam dinding.
        """
        self._pump(0.0)
        return self._tsim if self._tsim is not None else time.monotonic()

    def _sleep_sim(self, dt: float, wall_factor: float = 50.0):
        """Tunggu sampai waktu simulasi maju `dt` detik (dengan batas jam dinding)."""
        t0 = self.now()
        wall_end = time.monotonic() + dt * wall_factor + 5.0
        while self.now() - t0 < dt and time.monotonic() < wall_end:
            self._pump(0.005)

    def _pump(self, timeout: float = 0.0):
        end = time.monotonic() + timeout
        while True:
            got = False
            for i, c in enumerate(self.conns):
                m = c.recv_match(type=["GLOBAL_POSITION_INT", "STATUSTEXT"], blocking=False)
                while m is not None:
                    got = True
                    if m.get_type() == "STATUSTEXT":
                        self._status(i, m)
                    else:
                        self._update(i, m)
                    m = c.recv_match(type=["GLOBAL_POSITION_INT", "STATUSTEXT"], blocking=False)
            if time.monotonic() >= end:
                break
            if not got:
                time.sleep(0.005)

    def _status(self, i, m):
        """Cetak pesan penting ArduPilot (PreArm, EKF, dll.) sekali per drone."""
        if m.severity <= 4 and (i, m.text) not in self._seen_text:
            self._seen_text.add((i, m.text))
            print(f"[drone {i}] {m.text}")

    def _update(self, i, m):
        lat, lon, alt = m.lat * 1e-7, m.lon * 1e-7, m.alt * 1e-3
        lat0, lon0, alt0 = self.ref
        north = math.radians(lat - lat0) * EARTH_R
        east = math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0))
        self._pos[i] = (north, east, alt - alt0)
        self._vel[i] = (m.vx / 100.0, m.vy / 100.0, -m.vz / 100.0)
        if i == 0:
            self._tsim = m.time_boot_ms / 1000.0

    def positions(self) -> np.ndarray:
        self._pump(0.0)
        return self._pos.copy()

    def velocities(self) -> np.ndarray:
        return self._vel.copy()

    def wait_positions(self, timeout: float = 60.0):
        end = time.monotonic() + timeout
        while np.isnan(self._pos).any():
            self._pump(0.2)
            if time.monotonic() > end:
                raise TimeoutError("posisi GPS belum diterima dari semua drone")

    # -- persiapan terbang --------------------------------------------------
    def arm_and_takeoff(self, alts):
        self._pump(0.5)
        flying = []
        for i, c in enumerate(self.conns):
            if c.motors_armed() and self._pos[i, 2] > 1.0:
                print(f"[drone {i}] sudah di udara, takeoff dilewati")
                continue
            flying.append(i)
            t0 = self.now()           # batas waktu dalam waktu simulasi
            while c.flightmode != "GUIDED":   # GUIDED ditolak sebelum EKF punya posisi
                c.set_mode("GUIDED")
                self._sleep_sim(1.0)
                if self.now() - t0 > 120:
                    raise TimeoutError(f"drone {i} tidak mau masuk GUIDED (EKF belum siap?)")
            while not c.motors_armed():
                c.arducopter_arm()
                self._sleep_sim(1.0)
                if self.now() - t0 > 120:
                    raise TimeoutError(f"drone {i} gagal arm (cek pre-arm/EKF)")
            print(f"[drone {i}] armed")
            self._takeoff(c, float(alts[i]))
        if flying:
            alts = np.asarray(alts, float)
            self._wait_until(lambda p: np.all(np.abs(p[flying, 2] - alts[flying]) < 0.5), 60,
                             "takeoff")

    def _takeoff(self, c, alt: float, tries: int = 10):
        mav = self.mavutil.mavlink
        for _ in range(tries):
            c.mav.command_long_send(c.target_system, c.target_component,
                                    mav.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, alt)
            ack = c.recv_match(type="COMMAND_ACK", blocking=True, timeout=1.5)
            if ack is not None and ack.command == mav.MAV_CMD_NAV_TAKEOFF and ack.result == 0:
                return
            if not c.motors_armed():
                c.arducopter_arm()
                time.sleep(0.5)
        raise RuntimeError(f"takeoff sysid {c.target_system} ditolak")

    def goto(self, targets: np.ndarray, tol: float = 0.5, timeout: float = 90):
        """Terbang ke posisi awal eksperimen (koordinat bersama)."""
        lat0, lon0, alt0 = self.ref
        for c, (x, y, z) in zip(self.conns, targets):
            lat = lat0 + math.degrees(x / EARTH_R)
            lon = lon0 + math.degrees(y / (EARTH_R * math.cos(math.radians(lat0))))
            c.mav.set_position_target_global_int_send(
                0, c.target_system, c.target_component,
                self.mavutil.mavlink.MAV_FRAME_GLOBAL_INT,
                0b0000110111111000, int(lat * 1e7), int(lon * 1e7), float(alt0 + z),
                0, 0, 0, 0, 0, 0, 0, 0)
        self._wait_until(lambda p: np.all(np.linalg.norm(p - targets, axis=1) < tol),
                         timeout, "menuju posisi awal")
        self.send_velocity(np.zeros((self.n, 3)), 2.0)

    def _wait_until(self, cond, timeout, what):
        """Tunggu `cond(posisi)` paling lama `timeout` detik waktu simulasi."""
        t0 = self.now()
        while self.now() - t0 < timeout:
            self._pump(0.2)
            if not np.isnan(self._pos).any() and cond(self._pos):
                return
        raise TimeoutError(f"timeout saat {what}")

    # -- kendali kecepatan --------------------------------------------------
    def send_velocity(self, vcmd: np.ndarray, hold: float):
        """Kirim kecepatan (utara, timur, atas) lalu tahan selama `hold` detik."""
        for c, (vn, ve, vu) in zip(self.conns, vcmd):
            c.mav.set_position_target_local_ned_send(
                0, c.target_system, c.target_component,
                self.mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                0b0000110111000111,  # hanya vx, vy, vz; yaw diabaikan
                0, 0, 0, float(vn), float(ve), float(-vu), 0, 0, 0, 0, 0)
        self._sleep_sim(hold)

    def land(self):
        for c in self.conns:
            c.set_mode("LAND")
