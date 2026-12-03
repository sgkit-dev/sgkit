from pathlib import Path
from typing import Any, Hashable, Mapping, Tuple, Union

import dask.array as da
import numpy as np

ArrayLike = Union[np.ndarray, da.Array]
DType = Any
NDArray = Any
PathType = Union[str, Path]
RandomStateType = Union[np.random.RandomState, da.random.RandomState, int]

_ChunkDim = Union[str, int, Tuple[int, ...], None]
ChunkType = Union[_ChunkDim, Tuple[Tuple[int, ...], ...], Mapping[Hashable, _ChunkDim]]
