"""
radar_simulator.py
------------------
Synthetic automotive radar point cloud generator.

Each radar frame contains N points, each described by:
  - range     : distance from sensor [m]
  - azimuth   : horizontal angle [rad]
  - elevation : vertical angle [rad]  (set to ~0 for 2D radar)
  - doppler   : radial velocity [m/s]
  - rcs       : radar cross-section / intensity proxy [dBsm]

Scene objects supported:
  - Car       : large RCS, can move fast
  - Pedestrian: small RCS, slow
  - Wall      : large RCS, stationary, elongated
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


# ─────────────────────────────────────────────
#  Scene primitives
# ─────────────────────────────────────────────

@dataclass
class SceneObject:
    label: str
    x: float          # forward distance [m]
    y: float          # lateral offset [m]
    vx: float = 0.0   # forward velocity [m/s]
    vy: float = 0.0   # lateral velocity [m/s]
    rcs_mean: float = 10.0   # mean radar cross-section [dBsm]
    rcs_std: float = 2.0
    n_points: int = 5        # how many detections per frame
    extent: float = 1.0      # object half-width for point spread [m]


OBJECT_TEMPLATES = {
    "car":        SceneObject("car",        x=0, y=0, rcs_mean=15.0, rcs_std=3.0, n_points=8,  extent=1.5),
    "pedestrian": SceneObject("pedestrian", x=0, y=0, rcs_mean=2.0,  rcs_std=1.5, n_points=3,  extent=0.3),
    "wall":       SceneObject("wall",       x=0, y=0, rcs_mean=20.0, rcs_std=2.0, n_points=12, extent=4.0),
}


# ─────────────────────────────────────────────
#  Single frame generator
# ─────────────────────────────────────────────

class RadarFrameGenerator:
    """
    Generates one radar frame for a given scene configuration.

    Sensor model:
      - Max range: 100 m
      - FOV: ±60° azimuth, ±10° elevation
      - Range noise: σ = 0.1 m
      - Azimuth noise: σ = 0.5°
      - Doppler noise: σ = 0.05 m/s
      - RCS noise: from object template
    """

    RANGE_MAX   = 100.0
    AZ_FOV      = np.deg2rad(60.0)
    EL_FOV      = np.deg2rad(10.0)
    RANGE_NOISE = 0.10
    AZ_NOISE    = np.deg2rad(0.5)
    EL_NOISE    = np.deg2rad(0.3)
    DOPPLER_NOISE = 0.05

    def __init__(self, rng: Optional[np.random.Generator] = None):
        self.rng = rng or np.random.default_rng()

    def object_to_points(self, obj: SceneObject) -> np.ndarray:
        """
        Convert one SceneObject into a set of noisy point detections.
        Returns array of shape (n_points, 5) = [range, az, el, doppler, rcs]
        """
        n = obj.n_points

        # Spread points across object extent
        dx = self.rng.uniform(-obj.extent, obj.extent, n)
        dy = self.rng.uniform(-obj.extent * 0.3, obj.extent * 0.3, n)

        px = obj.x + dx
        py = obj.y + dy

        # Spherical coordinates
        r   = np.sqrt(px**2 + py**2) + self.rng.normal(0, self.RANGE_NOISE, n)
        az  = np.arctan2(py, px)     + self.rng.normal(0, self.AZ_NOISE, n)
        el  = self.rng.normal(0, self.EL_NOISE, n)

        # Doppler: radial component of velocity + noise
        unit_x = px / (np.sqrt(px**2 + py**2) + 1e-6)
        unit_y = py / (np.sqrt(px**2 + py**2) + 1e-6)
        doppler = -(obj.vx * unit_x + obj.vy * unit_y) + self.rng.normal(0, self.DOPPLER_NOISE, n)

        # RCS
        rcs = self.rng.normal(obj.rcs_mean, obj.rcs_std, n)

        pts = np.stack([r, az, el, doppler, rcs], axis=1)

        # Clip to sensor FOV and max range
        mask = (r > 0.5) & (r < self.RANGE_MAX) & (np.abs(az) < self.AZ_FOV)
        return pts[mask]

    def generate_frame(self, objects: List[SceneObject], max_points: int = 64) -> np.ndarray:
        """
        Generate one complete radar frame.
        Returns tensor of shape (max_points, 5), zero-padded if fewer detections.
        """
        all_pts = []
        for obj in objects:
            pts = self.object_to_points(obj)
            all_pts.append(pts)

        if all_pts:
            frame = np.concatenate(all_pts, axis=0)
        else:
            frame = np.zeros((0, 5))

        # Truncate or pad
        if len(frame) >= max_points:
            idx = self.rng.choice(len(frame), max_points, replace=False)
            frame = frame[idx]
        else:
            pad = np.zeros((max_points - len(frame), 5))
            frame = np.concatenate([frame, pad], axis=0)

        return frame.astype(np.float32)


# ─────────────────────────────────────────────
#  Scene factory  — randomises object positions
# ─────────────────────────────────────────────

class SceneFactory:
    """
    Generates random but physically plausible automotive scenes.
    Three canonical scenarios:
      0 - Highway  : fast car ahead, no pedestrians
      1 - Urban    : slow cars + pedestrian
      2 - Parking  : parked cars + walls
    """

    def __init__(self, rng: Optional[np.random.Generator] = None):
        self.rng = rng or np.random.default_rng()

    def highway_scene(self) -> List[SceneObject]:
        import copy
        car = copy.deepcopy(OBJECT_TEMPLATES["car"])
        car.x = self.rng.uniform(15, 80)
        car.y = self.rng.uniform(-1.8, 1.8)
        car.vx = self.rng.uniform(-30, -5)   # approaching
        objects = [car]
        if self.rng.random() > 0.4:
            car2 = copy.deepcopy(OBJECT_TEMPLATES["car"])
            car2.x = self.rng.uniform(30, 90)
            car2.y = self.rng.choice([-3.5, 3.5])
            car2.vx = self.rng.uniform(-25, -5)
            objects.append(car2)
        return objects

    def urban_scene(self) -> List[SceneObject]:
        import copy
        objects = []
        car = copy.deepcopy(OBJECT_TEMPLATES["car"])
        car.x = self.rng.uniform(5, 30)
        car.y = self.rng.uniform(-2, 2)
        car.vx = self.rng.uniform(-10, 0)
        objects.append(car)

        ped = copy.deepcopy(OBJECT_TEMPLATES["pedestrian"])
        ped.x = self.rng.uniform(3, 20)
        ped.y = self.rng.uniform(-5, 5)
        ped.vx = self.rng.uniform(-2, 2)
        ped.vy = self.rng.uniform(-1, 1)
        objects.append(ped)
        return objects

    def parking_scene(self) -> List[SceneObject]:
        import copy
        objects = []
        for _ in range(self.rng.integers(2, 4)):
            car = copy.deepcopy(OBJECT_TEMPLATES["car"])
            car.x = self.rng.uniform(3, 25)
            car.y = self.rng.uniform(-6, 6)
            car.vx = 0.0
            objects.append(car)
        wall = copy.deepcopy(OBJECT_TEMPLATES["wall"])
        wall.x = self.rng.uniform(20, 40)
        wall.y = self.rng.uniform(-2, 2)
        objects.append(wall)
        return objects

    def sample_scene(self) -> List[SceneObject]:
        choice = self.rng.integers(0, 3)
        if choice == 0:
            return self.highway_scene()
        elif choice == 1:
            return self.urban_scene()
        else:
            return self.parking_scene()


# ─────────────────────────────────────────────
#  PyTorch Dataset
# ─────────────────────────────────────────────

class RadarDataset(Dataset):
    """
    PyTorch Dataset of synthetic radar frames.

    Args:
        n_frames   : number of frames to generate
        max_points : fixed point cloud size (zero-padded)
        seed       : reproducibility seed
        normalize  : whether to apply per-feature z-score normalisation

    Item shape: (max_points, 5)  dtype=float32
    Features:  [range, azimuth, elevation, doppler, rcs]
    """

    FEATURE_NAMES = ["range_m", "azimuth_rad", "elevation_rad", "doppler_mps", "rcs_dbsm"]

    def __init__(
        self,
        n_frames: int = 5000,
        max_points: int = 64,
        seed: int = 42,
        normalize: bool = True,
    ):
        self.n_frames   = n_frames
        self.max_points = max_points
        self.normalize  = normalize

        rng = np.random.default_rng(seed)
        frame_gen = RadarFrameGenerator(rng)
        scene_factory = SceneFactory(rng)

        frames = []
        for _ in range(n_frames):
            scene  = scene_factory.sample_scene()
            frame  = frame_gen.generate_frame(scene, max_points)
            frames.append(frame)

        self.data = np.stack(frames, axis=0)          # (N, max_points, 5)

        # Compute normalisation statistics on non-zero points only
        mask = self.data[..., 0] > 0                  # range > 0 → real detection
        valid = self.data[mask]                        # (M, 5)
        self.mean = valid.mean(axis=0)
        self.std  = valid.std(axis=0) + 1e-6

    def __len__(self):
        return self.n_frames

    def __getitem__(self, idx: int) -> torch.Tensor:
        frame = self.data[idx].copy()                 # (max_points, 5)
        if self.normalize:
            mask = frame[:, 0] > 0
            frame[mask] = (frame[mask] - self.mean) / self.std
        return torch.from_numpy(frame)                # (max_points, 5)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Undo normalisation. x: (..., 5)"""
        mean = torch.tensor(self.mean, dtype=x.dtype, device=x.device)
        std  = torch.tensor(self.std,  dtype=x.dtype, device=x.device)
        return x * std + mean


# ─────────────────────────────────────────────
#  Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    ds = RadarDataset(n_frames=100, max_points=64, seed=0)
    print(f"Dataset size : {len(ds)}")
    print(f"Frame shape  : {ds[0].shape}")
    print(f"Feature mean : {ds.mean.round(3)}")
    print(f"Feature std  : {ds.std.round(3)}")
