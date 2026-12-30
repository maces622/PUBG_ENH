"""PUBG 迫击炮辅助 (端侧视觉管线): 截图像素 → 世界坐标 → 迫击炮刻度。"""
from .ballistics import MortarSolution, m_from_observation, solve_mortar
from .geometry import Registration, RegistrationError
from .heightmap import HeightMap
from .layout import Layout
from .maps import BaseMap, MapRegistry, MapSpec
from .markers import Marker, detect_markers
from .registration import Registrar

__all__ = [
    "BaseMap", "MapRegistry", "MapSpec", "Registrar", "Registration", "RegistrationError",
    "Layout", "HeightMap", "Marker", "detect_markers", "MortarSolution", "solve_mortar", "m_from_observation",
]
