# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
import torch
import torchaudio


TTransformIn = TypeVar("TTransformIn")
TTransformOut = TypeVar("TTransformOut")
Transform = Callable[[TTransformIn], TTransformOut]


@dataclass
class ToTensor:
    """Extracts the specified ``fields`` from a numpy structured array
    and stacks them into a ``torch.Tensor``.

    Following TNC convention as a default, the returned tensor is of shape
    (time, field/batch, electrode_channel).

    Args:
        fields (list): List of field names to be extracted from the passed in
            structured numpy ndarray.
        stack_dim (int): The new dimension to insert while stacking
            ``fields``. (default: 1)
    """

    fields: Sequence[str] = ("emg_left", "emg_right")
    stack_dim: int = 1

    def __call__(self, data: np.ndarray) -> torch.Tensor:
        return torch.stack(
            [torch.as_tensor(data[f]) for f in self.fields], dim=self.stack_dim
        )


@dataclass
class Lambda:
    """Applies a custom lambda function as a transform.

    Args:
        lambd (lambda): Lambda to wrap within.
    """

    lambd: Transform[Any, Any]

    def __call__(self, data: Any) -> Any:
        return self.lambd(data)


@dataclass
class ForEach:
    """Applies the provided ``transform`` over each item of a batch
    independently. By default, assumes the input is of shape (T, N, ...).

    Args:
        transform (Callable): The transform to apply to each batch item of
            the input tensor.
        batch_dim (int): The bach dimension, i.e., the dim along which to
            unstack/unbind the input tensor prior to mapping over
            ``transform`` and restacking. (default: 1)
    """

    transform: Transform[torch.Tensor, torch.Tensor]
    batch_dim: int = 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.transform(t) for t in tensor.unbind(self.batch_dim)],
            dim=self.batch_dim,
        )


@dataclass
class Compose:
    """Compose a chain of transforms.

    Args:
        transforms (list): List of transforms to compose.
    """

    transforms: Sequence[Transform[Any, Any]]

    def __call__(self, data: Any) -> Any:
        for transform in self.transforms:
            data = transform(data)
        return data


@dataclass
class RandomBandRotation:
    """Applies band rotation augmentation by shifting the electrode channels
    by an offset value randomly chosen from ``offsets``. By default, assumes
    the input is of shape (..., C).

    NOTE: If the input is 3D with batch dim (TNC), then this transform
    applies band rotation for all items in the batch with the same offset.
    To apply different rotations each batch item, use the ``ForEach`` wrapper.

    Args:
        offsets (list): List of integers denoting the offsets by which the
            electrodes are allowed to be shift. A random offset from this
            list is chosen for each application of the transform.
        channel_dim (int): The electrode channel dimension. (default: -1)
    """

    offsets: Sequence[int] = (-1, 0, 1)
    channel_dim: int = -1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        offset = np.random.choice(self.offsets) if len(self.offsets) > 0 else 0
        return tensor.roll(offset, dims=self.channel_dim)


@dataclass
class TemporalAlignmentJitter:
    """Applies a temporal jittering augmentation that randomly jitters the
    alignment of left and right EMG data by up to ``max_offset`` timesteps.
    The input must be of shape (T, ...).

    Args:
        max_offset (int): The maximum amount of alignment jittering in terms
            of number of timesteps.
        stack_dim (int): The dimension along which the left and right data
            are stacked. See ``ToTensor()``. (default: 1)
    """

    max_offset: int
    stack_dim: int = 1

    def __post_init__(self) -> None:
        assert self.max_offset >= 0

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.shape[self.stack_dim] == 2
        left, right = tensor.unbind(self.stack_dim)

        offset = np.random.randint(-self.max_offset, self.max_offset + 1)
        if offset > 0:
            left = left[offset:]
            right = right[:-offset]
        if offset < 0:
            left = left[:offset]
            right = right[-offset:]

        return torch.stack([left, right], dim=self.stack_dim)

@dataclass
class ResampleEMG:
    """Resamples time-domain EMG from ``source_hz`` to ``target_hz`` along the
    time dimension (dim 0 by default).  Uses polyphase resampling via
    ``torchaudio.functional.resample``.

    Args:
        target_hz (int): Desired output sampling rate.
        source_hz (int): Original sampling rate of the signal. (default: 2000)
    """

    target_hz: int
    source_hz: int = 2000

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.target_hz == self.source_hz:
            return tensor
        # tensor shape: (T, ...) — move time to last dim for torchaudio
        x = tensor.movedim(0, -1)  # (..., T)
        x = torchaudio.functional.resample(x, self.source_hz, self.target_hz)
        return x.movedim(-1, 0)  # (T', ...)



@dataclass
class LogSpectrogram:
    """Creates log10-scaled spectrogram from an EMG signal. In the case of
    multi-channeled signal, the channels are treated independently.
    The input must be of shape (T, ...) and the returned spectrogram
    is of shape (T, ..., freq).

    Args:
        n_fft (int): Size of FFT, creates n_fft // 2 + 1 frequency bins.
            (default: 64)
        hop_length (int): Number of samples to stride between consecutive
            STFT windows. (default: 16)
    """

    n_fft: int = 64
    hop_length: int = 16

    def __post_init__(self) -> None:
        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            normalized=True,
            # Disable centering of FFT windows to avoid padding inconsistencies
            # between train and test (due to differing window lengths), as well
            # as to be more faithful to real-time/streaming execution.
            center=False,
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor.movedim(0, -1)  # (T, ..., C) -> (..., C, T)
        spec = self.spectrogram(x)  # (..., C, freq, T)
        logspec = torch.log10(spec + 1e-6)  # (..., C, freq, T)
        return logspec.movedim(-1, 0)  # (T, ..., C, freq)


@dataclass
class ChannelSubset:
    """Keeps only the first ``n_channels`` electrode channels per band.

    For Task 3 (channel count vs CER): use n_channels in [4, 8, 12, 16] and set
    module.electrode_channels and module.in_features accordingly.
    Input (T, bands, C, freq) -> output (T, bands, n_channels, freq).
    """

    n_channels: int = 16

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        return specgram[:, :, : self.n_channels, :].contiguous()


@dataclass
class SpecAugment:
    """Applies time and frequency masking as per the paper
    "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
    Recognition, Park et al" (https://arxiv.org/abs/1904.08779).

    Args:
        n_time_masks (int): Maximum number of time masks to apply,
            uniformly sampled from 0. (default: 0)
        time_mask_param (int): Maximum length of each time mask,
            uniformly sampled from 0. (default: 0)
        iid_time_masks (int): Whether to apply different time masks to
            each band/channel (default: True)
        n_freq_masks (int): Maximum number of frequency masks to apply,
            uniformly sampled from 0. (default: 0)
        freq_mask_param (int): Maximum length of each frequency mask,
            uniformly sampled from 0. (default: 0)
        iid_freq_masks (int): Whether to apply different frequency masks to
            each band/channel (default: True)
        mask_value (float): Value to assign to the masked columns (default: 0.)
    """

    n_time_masks: int = 0
    time_mask_param: int = 0
    iid_time_masks: bool = True
    n_freq_masks: int = 0
    freq_mask_param: int = 0
    iid_freq_masks: bool = True
    mask_value: float = 0.0

    def __post_init__(self) -> None:
        self.time_mask = torchaudio.transforms.TimeMasking(
            self.time_mask_param, iid_masks=self.iid_time_masks
        )
        self.freq_mask = torchaudio.transforms.FrequencyMasking(
            self.freq_mask_param, iid_masks=self.iid_freq_masks
        )

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # (T, ..., C, freq) -> (..., C, freq, T)
        x = specgram.movedim(0, -1)

        # Time masks
        n_t_masks = np.random.randint(self.n_time_masks + 1)
        for _ in range(n_t_masks):
            x = self.time_mask(x, mask_value=self.mask_value)

        # Frequency masks
        n_f_masks = np.random.randint(self.n_freq_masks + 1)
        for _ in range(n_f_masks):
            x = self.freq_mask(x, mask_value=self.mask_value)

        # (..., C, freq, T) -> (T, ..., C, freq)
        return x.movedim(-1, 0)


@dataclass
class TimeWarp:
    """Random time warping along the time axis of a spectrogram.

    Expects input of shape (T, bands, C, freq) and returns the same shape.
    """

    low: float = 0.95
    high: float = 1.05

    def __post_init__(self) -> None:
        assert self.low > 0 and self.high > 0 and self.low <= self.high

    def __call__(self, specgram: torch.Tensor) -> torch.Tensor:
        # specgram: (T, bands, C, freq)
        T = specgram.shape[0]
        bands = specgram.shape[1]
        C = specgram.shape[2]
        Freq = specgram.shape[3]

        warp_factor = float(np.random.uniform(self.low, self.high))
        new_T = max(1, int(round(T * warp_factor)))

        # (T, bands, C, freq) -> (1, bands*C, T, freq)
        x = specgram.permute(1, 2, 3, 0)  # (bands, C, freq, T)
        x = x.permute(0, 1, 3, 2).reshape(1, bands * C, T, Freq)  # (1, bands*C, T, freq)

        x = torch.nn.functional.interpolate(
            x, size=(new_T, Freq), mode="bilinear", align_corners=False
        )

        # Pad or crop back to original T
        if new_T >= T:
            x = x[:, :, :T, :]
        else:
            pad = torch.zeros(
                1, x.shape[1], T - new_T, Freq, device=x.device, dtype=x.dtype
            )
            x = torch.cat([x, pad], dim=2)

        # (1, bands*C, T, freq) -> (T, bands, C, freq)
        return x.reshape(bands, C, T, Freq).permute(2, 0, 1, 3)


@dataclass
class AddGaussianNoise:
    """Adds i.i.d. Gaussian noise to a time-domain EMG tensor.

    Assumes input is a float tensor of shape (T, bands, C) (after `ToTensor`).

    Args:
        std: Noise standard deviation. If `relative=True`, the effective std per
            channel is `std * channel_std` computed over time.
        relative: Whether to scale noise by per-channel std over time.
        eps: Small constant to avoid zero std.
    """

    std: float = 0.0
    relative: bool = True
    eps: float = 1e-6

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.std <= 0:
            return tensor

        x = tensor
        if self.relative:
            # Per-(band, channel) std over time: (bands, C)
            ch_std = x.std(dim=0, keepdim=True).clamp_min(self.eps)
            noise = torch.randn_like(x) * (self.std * ch_std)
        else:
            noise = torch.randn_like(x) * self.std

        return x + noise




@dataclass
class RandomAmplitudeScaling:
    """Randomly scales the amplitude of a time-domain EMG tensor.

    Assumes input is a float tensor of shape (T, bands, C) (after `ToTensor`).
    """

    low: float = 0.95
    high: float = 1.05

    def __post_init__(self) -> None:
        assert self.low > 0 and self.high > 0 and self.low <= self.high

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        scale = float(np.random.uniform(self.low, self.high))
        return tensor * scale

@dataclass
class BandpassFilter:
    """Applies a bandpass filter to time-domain EMG.

    Assumes input is a float tensor of shape (T, bands, C) and sampling rate
    `sample_rate` (Hz). Filtering is applied independently per (band, channel).
    """

    sample_rate: int = 2000
    lowcut_hz: float = 20.0
    highcut_hz: float = 500.0

    def __post_init__(self) -> None:
        assert self.sample_rate > 0
        assert 0.0 <= self.lowcut_hz < self.highcut_hz
        assert self.highcut_hz < self.sample_rate / 2

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # (T, bands, C) -> (bands*C, T)
        x = tensor.permute(1, 2, 0).reshape(-1, tensor.shape[0])

        # torchaudio biquad expects (channels, time)
        y = torchaudio.functional.highpass_biquad(
            x, sample_rate=self.sample_rate, cutoff_freq=self.lowcut_hz
        )
        y = torchaudio.functional.lowpass_biquad(
            y, sample_rate=self.sample_rate, cutoff_freq=self.highcut_hz
        )

        # (bands*C, T) -> (T, bands, C)
        return y.reshape(tensor.shape[1], tensor.shape[2], tensor.shape[0]).permute(
            2, 0, 1
        )