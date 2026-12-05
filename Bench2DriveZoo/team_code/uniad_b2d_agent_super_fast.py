"""
UniAD Bench2Drive closed-loop agent (super-fast).

CARLA renders RGB at 640x360 (0.4x of the default 1600x900). lidar2img rows 0/1
are scaled by the same factor; lidar2cam / lidar2ego are unchanged. The default
UniAD inference pipeline still pads height to a multiple of 32 (360 -> 384).

Use as a drop-in replacement for uniad_b2d_agent.py via TEAM_AGENT path.
B2D UniAD weights were trained at 1600x900; lower-res closed-loop is faster
but may shift metrics — benchmark before relying on scores.
"""
import os
import json
import datetime
import pathlib
import time
import math
from collections import deque
from collections import OrderedDict
# Import torch before carla: on some Linux setups Carla's native libs load first and
# break subsequent CUDA init in the same interpreter (torch.cuda.is_available() stays False).
import torch
import cv2
import carla
import numpy as np
from PIL import Image
from torchvision import transforms as T
from Bench2DriveZoo.team_code.pid_controller import PIDController
from Bench2DriveZoo.team_code.planner import RoutePlanner
from leaderboard.autoagents import autonomous_agent
from mmcv import Config
from mmcv.models import build_model
from mmcv.utils import (get_dist_info, init_dist, load_checkpoint, wrap_fp16_model)
from mmcv.datasets.pipelines import Compose
from mmcv.parallel.collate import collate as mm_collate_to_batch_form
from mmcv.core.bbox import get_box_type
from pyquaternion import Quaternion
from scipy.optimize import fsolve

SAVE_PATH = os.environ.get('SAVE_PATH', None)
# SAVE_IMAGES: 'all'/'1' = all 6 RGB + BEV; 'front' = rgb_front only; '0'/'none'/'false' = no images
_SAVE_IMAGES_MODE = os.environ.get('SAVE_IMAGES', 'all').strip().lower()
SAVE_FRONT_IMAGE = _SAVE_IMAGES_MODE not in ('0', 'false', 'no', 'off', 'none')
SAVE_OTHER_IMAGES = _SAVE_IMAGES_MODE not in ('0', 'false', 'no', 'off', 'none', 'front')
IS_BENCH2DRIVE = os.environ.get('IS_BENCH2DRIVE', None)

# Super-fast: CARLA native resolution vs default B2D calibration resolution.
CAM_WIDTH = 640
CAM_HEIGHT = 360
FULL_WIDTH = 1600
FULL_HEIGHT = 900
LIDAR2IMG_SCALE = CAM_WIDTH / FULL_WIDTH  # 0.4; height scale is identical (360/900)


def get_entry_point():
    return 'UniadAgent'


class UniadAgent(autonomous_agent.AutonomousAgent):
    def setup(self, path_to_conf_file):
        self.track = autonomous_agent.Track.SENSORS
        self.steer_step = 0
        self.last_moving_status = 0
        self.last_moving_step = -1
        self.last_steers = deque()
        self.pidcontroller = PIDController()
        self.config_path = path_to_conf_file.split('+')[0]
        self.ckpt_path = path_to_conf_file.split('+')[1]
        if IS_BENCH2DRIVE:
            self.save_name = path_to_conf_file.split('+')[-1]
        else:
            now = datetime.datetime.now()
            self.save_name = '_'.join(
                map(lambda x: '%02d' % x, (now.month, now.day, now.hour, now.minute, now.second))
            )
        self.step = -1
        self.wall_start = time.time()
        self.initialized = False
        cfg = Config.fromfile(self.config_path)
        # no test-time collision optimisation, as in E2ERep's open-loop runs (scripts/run_experiment.py)
        cfg.model['planning_head']['use_col_optim'] = False
        cfg.model['motion_head']['anchor_info_path'] = os.path.join(
            'Bench2DriveZoo', cfg.model['motion_head']['anchor_info_path']
        )
        if hasattr(cfg, 'plugin'):
            if cfg.plugin:
                import importlib
                if hasattr(cfg, 'plugin_dir'):
                    plugin_dir = cfg.plugin_dir
                    plugin_dir = os.path.join("Bench2DriveZoo", plugin_dir)
                    _module_dir = os.path.dirname(plugin_dir)
                    _module_dir = _module_dir.split('/')
                    _module_path = _module_dir[0]
                    for m in _module_dir[1:]:
                        _module_path = _module_path + '.' + m
                    print(_module_path)
                    plg_lib = importlib.import_module(_module_path)

        self.model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        checkpoint = load_checkpoint(self.model, self.ckpt_path, map_location='cpu', strict=True)
        if not torch.cuda.is_available():
            cv = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
            raise RuntimeError(
                "torch.cuda.is_available() is False before model.cuda(). "
                f"CUDA_VISIBLE_DEVICES={cv!r}. "
                "Use a GPU machine, fix drivers, and check: "
                "CUDA_VISIBLE_DEVICES=0 python -c \"import torch; print(torch.cuda.is_available())\""
            )
        self.model.cuda()
        self.model.eval()
        self.inference_only_pipeline = []
        for inference_only_pipeline in cfg.inference_only_pipeline:
            if inference_only_pipeline["type"] not in ['LoadMultiViewImageFromFilesInCeph']:
                self.inference_only_pipeline.append(inference_only_pipeline)
        self.inference_only_pipeline = Compose(self.inference_only_pipeline)
        self.takeover = False
        self.stop_time = 0
        self.takeover_time = 0
        self.save_path = None
        self._im_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.last_steers = deque()
        self.lat_ref, self.lon_ref = 42.0, 2.0
        control = carla.VehicleControl()
        control.steer = 0.0
        control.throttle = 0.0
        control.brake = 0.0
        self.prev_control = control
        if SAVE_PATH is not None:
            string = self.save_name
            self.save_path = pathlib.Path(os.environ['SAVE_PATH']) / string
            self.save_path.mkdir(parents=True, exist_ok=False)
            if SAVE_FRONT_IMAGE:
                (self.save_path / 'rgb_front').mkdir()
            if SAVE_OTHER_IMAGES:
                (self.save_path / 'rgb_front_right').mkdir()
                (self.save_path / 'rgb_front_left').mkdir()
                (self.save_path / 'rgb_back').mkdir()
                (self.save_path / 'rgb_back_right').mkdir()
                (self.save_path / 'rgb_back_left').mkdir()
                (self.save_path / 'bev').mkdir()
            (self.save_path / 'meta').mkdir()

        # lidar2img for 1600x900, then scale rows 0/1 for 640x360 (same rule as VAD super-fast).
        orig_lidar2img = {
            'CAM_FRONT': np.array([
                [1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -9.52000000e+02],
                [0.00000000e+00, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                [0.00000000e+00, 1.00000000e+00, 0.00000000e+00, -1.19000000e+00],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
            'CAM_FRONT_LEFT': np.array([
                [6.03961325e-14, 1.39475744e+03, 0.00000000e+00, -9.20539908e+02],
                [-3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                [-8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
            'CAM_FRONT_RIGHT': np.array([
                [1.31064327e+03, -4.77035138e+02, 0.00000000e+00, -4.06010608e+02],
                [3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                [8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
            'CAM_BACK': np.array([
                [-5.60166031e+02, -8.00000000e+02, 0.00000000e+00, -1.28800000e+03],
                [5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                [1.22464680e-16, -1.00000000e+00, 0.00000000e+00, -1.61000000e+00],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
            'CAM_BACK_LEFT': np.array([
                [-1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -6.84385123e+02],
                [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                [-9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
            'CAM_BACK_RIGHT': np.array([
                [3.60989788e+02, -1.34723223e+03, 0.00000000e+00, -1.04238127e+02],
                [4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                [9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00],
            ]),
        }
        self.lidar2img = {}
        for cam, mat in orig_lidar2img.items():
            scaled_mat = mat.copy()
            scaled_mat[0, :] *= LIDAR2IMG_SCALE
            scaled_mat[1, :] *= LIDAR2IMG_SCALE
            self.lidar2img[cam] = scaled_mat

        self.lidar2cam = {
            'CAM_FRONT': np.array([
                [1., 0., 0., 0.],
                [0., 0., -1., -0.24],
                [0., 1., 0., -1.19],
                [0., 0., 0., 1.],
            ]),
            'CAM_FRONT_LEFT': np.array([
                [0.57357644, 0.81915204, 0., -0.22517331],
                [0., 0., -1., -0.24],
                [-0.81915204, 0.57357644, 0., -0.82909407],
                [0., 0., 0., 1.],
            ]),
            'CAM_FRONT_RIGHT': np.array([
                [0.57357644, -0.81915204, 0., 0.22517331],
                [0., 0., -1., -0.24],
                [0.81915204, 0.57357644, 0., -0.82909407],
                [0., 0., 0., 1.],
            ]),
            'CAM_BACK': np.array([
                [-1., 0., 0., 0.],
                [0., 0., -1., -0.24],
                [0., -1., 0., -1.61],
                [0., 0., 0., 1.],
            ]),
            'CAM_BACK_LEFT': np.array([
                [-0.34202014, 0.93969262, 0., -0.25388956],
                [0., 0., -1., -0.24],
                [-0.93969262, -0.34202014, 0., -0.49288953],
                [0., 0., 0., 1.],
            ]),
            'CAM_BACK_RIGHT': np.array([
                [-0.34202014, -0.93969262, 0., 0.25388956],
                [0., 0., -1., -0.24],
                [0.93969262, -0.34202014, 0., -0.49288953],
                [0., 0., 0., 1.],
            ]),
        }
        self.lidar2ego = np.array([
            [0., 1., 0., -0.39],
            [-1., 0., 0., 0.],
            [0., 0., 1., 1.84],
            [0., 0., 0., 1.],
        ])

        topdown_extrinsics = np.array([
            [0.0, -0.0, -1.0, 50.0],
            [0.0, 1.0, -0.0, 0.0],
            [1.0, -0.0, 0.0, -0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        unreal2cam = np.array([[0, 1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
        self.coor2topdown = unreal2cam @ topdown_extrinsics
        # BEV 512x512 unchanged (visualization / save only).
        topdown_intrinsics = np.array([
            [548.993771650447, 0.0, 256.0, 0],
            [0.0, 548.993771650447, 256.0, 0],
            [0.0, 0.0, 1.0, 0],
            [0, 0, 0, 1.0],
        ])
        self.coor2topdown = topdown_intrinsics @ self.coor2topdown

    def _init(self):
        try:
            locx, locy = self._global_plan_world_coord[0][0].location.x, self._global_plan_world_coord[0][0].location.y
            lon, lat = self._global_plan[0][0]['lon'], self._global_plan[0][0]['lat']
            EARTH_RADIUS_EQUA = 6378137.0

            def equations(vars):
                x, y = vars
                eq1 = (
                    lon * math.cos(x * math.pi / 180)
                    - (locx * 180) / (math.pi * EARTH_RADIUS_EQUA)
                    - math.cos(x * math.pi / 180) * y
                )
                eq2 = (
                    math.log(math.tan((lat + 90) * math.pi / 360)) * EARTH_RADIUS_EQUA * math.cos(x * math.pi / 180)
                    + locy
                    - math.cos(x * math.pi / 180) * EARTH_RADIUS_EQUA * math.log(math.tan((90 + x) * math.pi / 360))
                )
                return [eq1, eq2]

            initial_guess = [0, 0]
            solution = fsolve(equations, initial_guess)
            self.lat_ref, self.lon_ref = solution[0], solution[1]
        except Exception as e:
            print(e, flush=True)
            self.lat_ref, self.lon_ref = 0, 0
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=self.lat_ref, lon_ref=self.lon_ref)
        self._route_planner.set_route(self._global_plan, True)
        self.initialized = True
        self.metric_info = {}

    def sensors(self):
        # Super-fast: CARLA renders 640x360; pipeline pads height 360 -> 384 for divisor 32.
        sensors = [
            {
                'type': 'sensor.camera.rgb',
                'x': 0.80, 'y': 0.0, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 70,
                'id': 'CAM_FRONT',
            },
            {
                'type': 'sensor.camera.rgb',
                'x': 0.27, 'y': -0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 70,
                'id': 'CAM_FRONT_LEFT',
            },
            {
                'type': 'sensor.camera.rgb',
                'x': 0.27, 'y': 0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 70,
                'id': 'CAM_FRONT_RIGHT',
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -2.0, 'y': 0.0, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 110,
                'id': 'CAM_BACK',
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -0.32, 'y': -0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 70,
                'id': 'CAM_BACK_LEFT',
            },
            {
                'type': 'sensor.camera.rgb',
                'x': -0.32, 'y': 0.55, 'z': 1.60,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0,
                'width': CAM_WIDTH, 'height': CAM_HEIGHT, 'fov': 70,
                'id': 'CAM_BACK_RIGHT',
            },
            {
                'type': 'sensor.other.imu',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 0.05,
                'id': 'IMU',
            },
            {
                'type': 'sensor.other.gnss',
                'x': -1.4, 'y': 0.0, 'z': 0.0,
                'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
                'sensor_tick': 0.01,
                'id': 'GPS',
            },
            {
                'type': 'sensor.speedometer',
                'reading_frequency': 20,
                'id': 'SPEED',
            },
        ]

        if IS_BENCH2DRIVE:
            sensors += [{
                'type': 'sensor.camera.rgb',
                'x': 0.0, 'y': 0.0, 'z': 50.0,
                'roll': 0.0, 'pitch': -90.0, 'yaw': 0.0,
                'width': 512, 'height': 512, 'fov': 5 * 10.0,
                'id': 'bev',
            }]
        return sensors

    def tick(self, input_data):
        self.step += 1
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 20]
        imgs = {}
        for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']:
            img = cv2.cvtColor(input_data[cam][1][:, :, :3], cv2.COLOR_BGR2RGB)
            _, img = cv2.imencode('.jpg', img, encode_param)
            img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            imgs[cam] = img
        bev = cv2.cvtColor(input_data['bev'][1][:, :, :3], cv2.COLOR_BGR2RGB)
        gps = input_data['GPS'][1][:2]
        speed = input_data['SPEED'][1]['speed']
        compass = input_data['IMU'][1][-1]
        acceleration = input_data['IMU'][1][:3]
        angular_velocity = input_data['IMU'][1][3:6]
        pos = self.gps_to_location(gps)
        near_node, near_command = self._route_planner.run_step(pos)
        if math.isnan(compass):
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        return {
            'imgs': imgs,
            'gps': gps,
            'pos': pos,
            'speed': speed,
            'compass': compass,
            'bev': bev,
            'acceleration': acceleration,
            'angular_velocity': angular_velocity,
            'command_near': near_command,
            'command_near_xy': near_node,
        }

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        if not self.initialized:
            self._init()
        tick_data = self.tick(input_data)
        results = {}
        results['lidar2img'] = []
        results['lidar2cam'] = []
        results['img'] = []
        results['folder'] = ' '
        results['scene_token'] = ' '
        results['frame_idx'] = 0
        results['timestamp'] = self.step / 20
        results['box_type_3d'], _ = get_box_type('LiDAR')

        for cam in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']:
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['img'].append(tick_data['imgs'][cam])
        results['lidar2img'] = np.stack(results['lidar2img'], axis=0)
        results['lidar2cam'] = np.stack(results['lidar2cam'], axis=0)

        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0
        ego_theta = -raw_theta + np.pi / 2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))

        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180
        results['can_bus'] = can_bus
        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        results['command'] = command

        theta_to_lidar = raw_theta
        command_near_xy = np.array([
            tick_data['command_near_xy'][0] - can_bus[0],
            -tick_data['command_near_xy'][1] - can_bus[1],
        ])
        rotation_matrix = np.array([
            [np.cos(theta_to_lidar), -np.sin(theta_to_lidar)],
            [np.sin(theta_to_lidar), np.cos(theta_to_lidar)],
        ])
        local_command_xy = rotation_matrix @ command_near_xy

        ego2world = np.eye(4)
        ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2, 3] = can_bus[0:2]
        lidar2global = ego2world @ self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3, 0:3]
        results['l2g_t'] = lidar2global[0:3, 3]
        stacked_imgs = np.stack(results['img'], axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape
        results = self.inference_only_pipeline(results)
        self.device = "cuda"
        input_data_batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, data in input_data_batch.items():
            if key != 'img_metas':
                if torch.is_tensor(data[0]):
                    data[0] = data[0].to(self.device)
        output_data_batch = self.model(input_data_batch, return_loss=False, rescale=True)
        out_truck = output_data_batch[0]['planning']['result_planning']['sdc_traj'][0].cpu().numpy()
        steer_traj, throttle_traj, brake_traj, metadata_traj = self.pidcontroller.control_pid(
            out_truck, tick_data['speed'], local_command_xy
        )
        if brake_traj < 0.05:
            brake_traj = 0.0
        if throttle_traj > brake_traj:
            brake_traj = 0.0
        if tick_data['speed'] > 5:
            throttle_traj = 0
        control = carla.VehicleControl()
        self.pid_metadata = metadata_traj
        self.pid_metadata['agent'] = 'uniad_super_fast'
        control.steer = np.clip(float(steer_traj), -1, 1)
        control.throttle = np.clip(float(throttle_traj), 0, 0.75)
        control.brake = np.clip(float(brake_traj), 0, 1)
        self.pid_metadata['steer'] = control.steer
        self.pid_metadata['throttle'] = control.throttle
        self.pid_metadata['brake'] = control.brake
        self.pid_metadata['steer_traj'] = float(steer_traj)
        self.pid_metadata['throttle_traj'] = float(throttle_traj)
        self.pid_metadata['brake_traj'] = float(brake_traj)
        self.pid_metadata['plan'] = out_truck.tolist()
        metric_info = self.get_metric_info()
        self.metric_info[self.step] = metric_info
        if SAVE_PATH is not None and self.step % 10 == 0:  # files are numbered step // 10
            self.save(tick_data)
        self.prev_control = control
        return control

    def save(self, tick_data):
        frame = self.step // 10
        # JPEG (quality 85) as in the VAD agent: about 5x smaller than PNG
        if SAVE_FRONT_IMAGE:
            Image.fromarray(tick_data['imgs']['CAM_FRONT']).save(self.save_path / 'rgb_front' / ('%04d.jpg' % frame), quality=85)
        if SAVE_OTHER_IMAGES:
            Image.fromarray(tick_data['imgs']['CAM_FRONT_LEFT']).save(self.save_path / 'rgb_front_left' / ('%04d.jpg' % frame), quality=85)
            Image.fromarray(tick_data['imgs']['CAM_FRONT_RIGHT']).save(self.save_path / 'rgb_front_right' / ('%04d.jpg' % frame), quality=85)
            Image.fromarray(tick_data['imgs']['CAM_BACK']).save(self.save_path / 'rgb_back' / ('%04d.jpg' % frame), quality=85)
            Image.fromarray(tick_data['imgs']['CAM_BACK_LEFT']).save(self.save_path / 'rgb_back_left' / ('%04d.jpg' % frame), quality=85)
            Image.fromarray(tick_data['imgs']['CAM_BACK_RIGHT']).save(self.save_path / 'rgb_back_right' / ('%04d.jpg' % frame), quality=85)
            Image.fromarray(tick_data['bev']).save(self.save_path / 'bev' / ('%04d.jpg' % frame), quality=85)
        outfile = open(self.save_path / 'meta' / ('%04d.json' % frame), 'w')
        json.dump(self.pid_metadata, outfile, indent=4)
        outfile.close()

        outfile = open(self.save_path / 'metric_info.json', 'w')
        json.dump(self.metric_info, outfile, indent=4)
        outfile.close()

    def destroy(self):
        del self.model
        torch.cuda.empty_cache()

    def gps_to_location(self, gps):
        EARTH_RADIUS_EQUA = 6378137.0
        lat, lon = gps
        scale = math.cos(self.lat_ref * math.pi / 180.0)
        my = math.log(math.tan((lat + 90) * math.pi / 360.0)) * (EARTH_RADIUS_EQUA * scale)
        mx = (lon * (math.pi * EARTH_RADIUS_EQUA * scale)) / 180.0
        y = scale * EARTH_RADIUS_EQUA * math.log(math.tan((90.0 + self.lat_ref) * math.pi / 360.0)) - my
        x = mx - scale * self.lon_ref * math.pi * EARTH_RADIUS_EQUA / 180.0
        return np.array([x, y])
