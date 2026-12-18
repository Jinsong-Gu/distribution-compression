from dataclasses import dataclass

import numpy as np


@dataclass
class Coordinates:
    x: np.array
    y: np.array
