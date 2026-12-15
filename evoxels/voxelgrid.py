import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from .boundary_conditions import CellCenteredBCs, StaggeredXBCs
from .fd_stencils import FDStencils


@dataclass
class Grid:
    """Handles most basic properties"""
    shape: tuple[int, int, int]
    origin: tuple[float, float, float]
    spacing: tuple[float, float, float]
    convention: str


@dataclass
class VoxelGrid(FDStencils):
    """Abstract backend adapter: handles array conversion and padding."""
    def __init__(self, grid: Grid, lib):
        self.shape   = grid.shape
        self.origin  = grid.origin
        self.spacing = grid.spacing
        self.convention = grid.convention
        self.lib = lib

        # Other grid information
        self.voxel_volume = self.spacing[0] * self.spacing[1] * self.spacing[2]
        self.size = self.to_backend(self.shape[0] * self.shape[1] * self.shape[2])
        self.div_dx = 1/self.to_backend(np.array(self.spacing))
        self.div_dx2 = 1/self.to_backend(np.array(self.spacing))**2

        # Boundary conditions
        if self.convention == 'cell_center':
            self.bc = CellCenteredBCs(self)
        elif self.convention == 'staggered_x':
            self.bc = StaggeredXBCs(self)

    # Operate on fields
    def to_backend(self, field):
        """Convert a NumPy array to the backend representation."""
        raise NotImplementedError

    def to_numpy(self, field):
        """Convert a backend array to ``numpy.ndarray``."""
        raise NotImplementedError

    def pad_periodic(self, field):
        """Pad a field with periodic boundary conditions."""
        raise NotImplementedError

    def pad_zeros(self, field):
        """Pad a field with zeros."""
        raise NotImplementedError

    def fftn(self, field, shape):
        """Compute the n-dimensional discrete Fourier transform."""
        raise NotImplementedError

    def real_of_ifftn(self, field, shape):
        """Return the real part of the inverse FFT."""
        raise NotImplementedError

    def expand_dim(self, field, dim):
        """Add a singleton dimension to ``field``."""
        raise NotImplementedError

    def squeeze(self, field, dim):
        """Remove ``dim`` from ``field``."""
        raise NotImplementedError

    def concatenate(self, fieldlist, dim):
        """Concatenate fields in ``fieldlist``."""
        raise NotImplementedError

    def set(self, field, index, value):
        """Set ``field[index]`` to ``value`` and return ``field``."""
        raise NotImplementedError
    
    def axes(self) -> tuple[Any, ...]:
        """ Returns the 1D coordinate arrays along each axis. """
        return tuple(self.arange(0, n) * self.spacing[i] + self.origin[i]
                     for i, n in enumerate(self.shape))
    
    def fft_axes(self) -> tuple[Any, ...]:
        return tuple(2 * self.lib.pi * self.fftfreq(points, step)
                     for points, step in zip(self.shape, self.spacing))
    
    def rfft_axes(self) -> tuple[Any, ...]:
        return tuple(2 * self.lib.pi * self.rfftfreq(points, step)
                     for points, step in zip(self.shape, self.spacing))
    
    def meshgrid(self) -> tuple[Any, ...]:
        """ Returns full 3D mesh grids for each axis. """
        ax = self.axes()
        return tuple(self.lib.meshgrid(*ax, indexing='ij'))
    
    def fft_mesh(self) -> tuple[Any, ...]:
        fft_axes = self.fft_axes()
        return tuple(self.lib.meshgrid(*fft_axes, indexing='ij'))
    
    # def rfft_mesh(self) -> Tuple[Any, ...]:
    #     rfft_axes = self.rfft_axes()
    #     return tuple(self.lib.meshgrid(*rfft_axes, indexing='ij'))
    
    def fft_k_squared(self):
        fft_axes = self.fft_axes()
        kx, ky, kz = self.lib.meshgrid(*fft_axes, indexing='ij')
        return kx**2 + ky**2 + kz**2
    
    def rfft_k_squared(self):
        a_x, a_y, _ = self.fft_axes()
        _, _, a_z = self.rfft_axes()
        kx, ky, kz = self.lib.meshgrid(a_x, a_y, a_z, indexing='ij')
        return kx**2 + ky**2 + kz**2
    
    def rfft_k_squared_nonperiodic(self):
        if self.convention == 'cell_center':
            a_x = 2*self.lib.pi*self.fftfreq(2*self.shape[0], self.spacing[0])
        else:   
            a_x = 2*self.lib.pi*self.fftfreq(2*self.shape[0]-2, self.spacing[0])
        _, a_y, _ = self.fft_axes()
        _, _, a_z = self.rfft_axes()
        kx, ky, kz = self.lib.meshgrid(a_x, a_y, a_z, indexing='ij')
        return kx**2 + ky**2 + kz**2

    def _fd_k_squared_from_axes(self, axes):
        """
        Modified wavenumber squared for the standard second-order
        central-difference Laplacian.

        k_i^2 -> 4 / dx_i^2 * sin^2(k_i dx_i / 2)
        """
        kx, ky, kz = self.lib.meshgrid(*axes, indexing='ij')
        dx, dy, dz = self.spacing
        return (
            4.0 / dx**2 * self.lib.sin(0.5 * kx * dx)**2
            + 4.0 / dy**2 * self.lib.sin(0.5 * ky * dy)**2
            + 4.0 / dz**2 * self.lib.sin(0.5 * kz * dz)**2
        )

    def fft_k_squared_fd(self):
        """
        Modified k^2 matching the second-order FD Laplacian
        for a full FFT.
        """
        return self._fd_k_squared_from_axes(self.fft_axes())

    def rfft_k_squared_fd(self):
        """
        Modified k^2 matching the second-order FD Laplacian
        for an rFFT along z.
        """
        a_x, a_y, _ = self.fft_axes()
        _, _, a_z = self.rfft_axes()

        return self._fd_k_squared_from_axes((a_x, a_y, a_z))

    def rfft_k_squared_nonperiodic_fd(self):
        """
        Modified k^2 matching the second-order FD Laplacian
        for the FFT representation used with non-periodic x BCs.
        """
        if self.convention == 'cell_center':
            a_x = 2*self.lib.pi*self.fftfreq(2*self.shape[0], self.spacing[0])
        else:   
            a_x = 2*self.lib.pi*self.fftfreq(2*self.shape[0]-2, self.spacing[0])
        _, a_y, _ = self.fft_axes()
        _, _, a_z = self.rfft_axes()

        return self._fd_k_squared_from_axes((a_x, a_y, a_z))

    def init_scalar_field(self, array):
        """Convert and pad a NumPy array for simulation."""
        field = self.to_backend(array)
        field = self.expand_dim(field, 0)
        return field

    def export_scalar_field_to_numpy(self, field):
        """Export backend field back to NumPy."""
        array = self.to_numpy(self.squeeze(field, 0))
        return array
    
    def average(self, field):
        """Return the spatial average of ``field``."""
        if field.shape[1:] == self.shape:
            if self.convention == 'cell_center':
                average = self.lib.mean(field, (1,2,3))
            elif self.convention == 'staggered_x':
                # Count first and last slice as half cells
                average = self.lib.sum(field[:,1:-1,:,:], (1,2,3)) \
                        + 0.5*self.lib.sum(field[:, 0,:,:], (1,2,3)) \
                        + 0.5*self.lib.sum(field[:,-1,:,:], (1,2,3))
                average /= (self.shape[0]-1) * self.shape[1] * self.shape[2]
        else:
            raise ValueError(
                f"The provided field must have the shape {self.shape}."
            )
        return average


class VoxelGridTorch(VoxelGrid):
    def __init__(self, grid: Grid, precision='float32', device: str='cuda'):
        """Create a torch backed grid.

        Args:
            grid: Grid description.
            precision: Floating point precision.
            device: Torch device string.
        """
        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch backend selected but 'torch' is not installed.")
        self.torch = torch

        # Handle torch device
        self.device = torch.device(device)
        if torch.device(device).type.startswith("cuda") and not torch.cuda.is_available():
            self.device = torch.device("cpu")
            warnings.warn(
                "CUDA not available, defaulting device to cpu. "
                "To avoid this warning, set device=torch.device('cpu')",
            )

        # Handle torch precision
        if precision == 'float32':
            self.precision = torch.float32
        if precision == 'float64':
            self.precision = torch.float64

        super().__init__(grid, torch)

    def to_backend(self, np_arr):
        return self.torch.tensor(np_arr, dtype=self.precision, device=self.device)

    def to_numpy(self, field):
        return field.cpu().numpy()

    def pad_periodic(self, field):
        return self.torch.nn.functional.pad(field, (1,1,1,1,1,1), mode='circular')

    def pad_zeros(self, field):
        return self.torch.nn.functional.pad(field, (1,1,1,1,1,1), mode='constant', value=0)

    def fftn(self, field, shape):
        return self.torch.fft.fftn(field, s=shape)

    def rfftn(self, field, shape):
        return self.torch.fft.rfftn(field, s=shape)

    def irfftn(self, field, shape):
        return self.torch.fft.irfftn(field, s=shape)

    def real_of_ifftn(self, field, shape):
        return self.torch.real(self.torch.fft.ifftn(field, s=shape))

    def expand_dim(self, field, dim):
        return field.unsqueeze(dim)

    def squeeze(self, field, dim):
        return self.torch.squeeze(field, dim)

    def concatenate(self, fieldlist, dim):
        return self.torch.cat(fieldlist, dim=dim)

    def argmax(self, field, dim=None, keepdim=False):
        return self.torch.argmax(field, dim=dim, keepdim=keepdim)

    def mean(self, field, dim=None, keepdim=False):
        return self.torch.mean(field, dim=dim, keepdim=keepdim)

    def sum(self, field, dim=None, keepdim=False):
        return self.torch.sum(field, dim=dim, keepdim=keepdim)

    def cumsum(self, field, dim=None):
        return self.torch.cumsum(field, dim=dim)
    
    def sort(self, field, dim=0, descending=False):
        vals, _ = self.torch.sort(field, dim=dim, descending=descending)
        return vals

    def arange(self, start, stop):
        return self.torch.arange(start, stop, dtype=self.precision, device=self.device)

    def fftfreq(self, n, d):
        return self.torch.fft.fftfreq(n, d, dtype=self.precision, device=self.device)

    def rfftfreq(self, n, d):
        return self.torch.fft.rfftfreq(n, d, dtype=self.precision, device=self.device)

    def take_along_dim(self, field, idx, dim=0):
        return self.torch.take_along_dim(field, idx, dim=dim)

    def set(self, field, index, value):
        field[index] = value
        return field


class VoxelGridJax(VoxelGrid):
    def __init__(self, grid: Grid, precision='float32'):
        """Create a JAX backed grid.

        Args:
            grid: Grid description.
            precision: Floating point precision for arrays.
        """
        try:
            import jax.numpy as jnp
        except ImportError:
            raise ImportError("JAX backend selected but 'jax' is not installed.")
        self.jnp = jnp
        self.precision = precision
        super().__init__(grid, jnp)

    def to_backend(self, np_arr):
        return self.jnp.array(np_arr, dtype=self.precision)

    def to_numpy(self, field):
        return np.array(field)

    def pad_periodic(self, field):
        pad_width = ((0, 0), (1, 1), (1, 1), (1, 1))
        return self.jnp.pad(field, pad_width, mode='wrap')

    def pad_zeros(self, field):
        pad_width = ((0, 0), (1, 1), (1, 1), (1, 1))
        return self.jnp.pad(field, pad_width, mode='constant', constant_values=0)

    def fftn(self, field, shape):
        return self.jnp.fft.fftn(field, s=shape)

    def rfftn(self, field, shape):
        return self.jnp.fft.rfftn(field, s=shape)

    def irfftn(self, field, shape):
        return self.jnp.fft.irfftn(field, s=shape)

    def real_of_ifftn(self, field, shape):
        return self.jnp.fft.ifftn(field, s=shape).real

    def expand_dim(self, field, dim):
        return self.jnp.expand_dims(field, dim)

    def squeeze(self, field, dim):
        return self.jnp.squeeze(field, axis=dim)

    def concatenate(self, fieldlist, dim):
        return self.jnp.concatenate(fieldlist, axis=dim)

    def argmax(self, field, dim=None, keepdim=False):
        return self.jnp.argmax(field, axis=dim, keepdims=keepdim)

    def mean(self, field, dim=None, keepdim=False):
        return self.jnp.mean(field, axis=dim, keepdims=keepdim)

    def sum(self, field, dim=None, keepdim=False):
        return self.jnp.sum(field, axis=dim, keepdims=keepdim)
    
    def cumsum(self, field, dim=None):
        return self.jnp.cumsum(field, axis=dim)

    def sort(self, field, dim=0, descending=False):
        return self.jnp.sort(field, axis=dim, descending=descending)

    def arange(self, start, stop):
        return self.jnp.arange(start, stop, dtype=self.precision)

    def fftfreq(self, n, d):
        return self.jnp.fft.fftfreq(n, d, dtype=self.precision)

    def rfftfreq(self, n, d):
        return self.jnp.fft.rfftfreq(n, d, dtype=self.precision)

    def take_along_dim(self, field, idx, dim=0):
        return self.jnp.take_along_axis(field, idx, axis=dim)

    def set(self, field, index, value):
        return field.at[index].set(value)
