#!/usr/bin/env python3
"""Buat dunia Gazebo (Harmonic) berisi N drone iris ArduPilot dengan port FDM berbeda.

Membutuhkan plugin ardupilot_gazebo yang sudah ter-build, karena model
`iris_with_ardupilot` disalin dari sana lalu port-nya diganti per drone.

  python3 gazebo/make_world.py --n 6 --models ~/ardupilot_gazebo/models
  export GZ_SIM_RESOURCE_PATH=$PWD/gazebo/generated/models:~/ardupilot_gazebo/models:$GZ_SIM_RESOURCE_PATH
  gz sim -v4 -r gazebo/generated/swarm.sdf
"""
import argparse
import os
import re
import shutil

WORLD = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="swarm_consensus">
    <physics name="1ms" type="ignore">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>

    <scene>
      <ambient>1.0 1.0 1.0</ambient>
      <background>0.75 0.85 0.95</background>
      <sky></sky>
    </scene>

    <spherical_coordinates>
      <latitude_deg>{lat}</latitude_deg>
      <longitude_deg>{lon}</longitude_deg>
      <elevation>{alt}</elevation>
      <heading_deg>0</heading_deg>
      <surface_model>EARTH_WGS84</surface_model>
    </spherical_coordinates>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>200 200</size></plane></geometry>
          <material><ambient>0.55 0.62 0.5 1</ambient><diffuse>0.55 0.62 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>

{drones}
  </world>
</sdf>
"""

INCLUDE = """    <include>
      <uri>model://iris_{i}</uri>
      <name>drone_{i}</name>
      <pose degrees="true">{x} {y} 0.195 0 0 90</pose>
    </include>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--models", default=os.path.expanduser("~/ardupilot_gazebo/models"),
                    help="folder models dari repo ardupilot_gazebo")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "generated"))
    ap.add_argument("--spacing", type=float, default=4.0)
    ap.add_argument("--lat", type=float, default=-6.8915)
    ap.add_argument("--lon", type=float, default=107.6107)
    ap.add_argument("--alt", type=float, default=770)
    a = ap.parse_args()

    src = os.path.join(a.models, "iris_with_ardupilot")
    if not os.path.isdir(src):
        raise SystemExit(f"tidak menemukan {src}; build ardupilot_gazebo dulu (lihat README)")

    mdir = os.path.join(a.out, "models")
    os.makedirs(mdir, exist_ok=True)
    includes = []
    for i in range(a.n):
        dst = os.path.join(mdir, f"iris_{i}")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        sdf_path = os.path.join(dst, "model.sdf")
        sdf = open(sdf_path).read()
        sdf = re.sub(r"<fdm_port_in>\d+</fdm_port_in>", f"<fdm_port_in>{9002 + 10 * i}</fdm_port_in>", sdf)
        sdf = sdf.replace('<model name="iris_with_ardupilot">', f'<model name="iris_{i}">')
        open(sdf_path, "w").write(sdf)
        cfg = os.path.join(dst, "model.config")
        if os.path.exists(cfg):
            c = open(cfg).read()
            c = re.sub(r"<name>.*?</name>", f"<name>iris_{i}</name>", c, count=1)
            open(cfg, "w").write(c)
        # drone di-spawn berjajar ke arah timur (sumbu x Gazebo = timur/ENU)
        includes.append(INCLUDE.format(i=i, x=a.spacing * i, y=0.0))

    world = WORLD.format(lat=a.lat, lon=a.lon, alt=a.alt, drones="\n".join(includes))
    with open(os.path.join(a.out, "swarm.sdf"), "w") as f:
        f.write(world)
    print("dunia ditulis ke", os.path.join(a.out, "swarm.sdf"))


if __name__ == "__main__":
    main()
