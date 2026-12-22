"""Host synthesis for the three-component ``bucketed-v1`` English MXQ bundle."""

from pathlib import Path

import numpy as np
import torch
from mblt_npu import MobilintNPUBackend
from torch import nn


class _BucketedMxq:
    def __init__(self, path: Path, length_axis: int, input_count: int, **npu_target):
        backend = MobilintNPUBackend(mxq_path=str(path), core_mode="single", **npu_target)
        try:
            backend.create()
            model = backend.mxq_model
            self.shapes = {}
            for index in range(model.get_num_model_variants()):
                shapes = model.get_model_variant_handle(index).get_model_input_shape()
                if len(shapes) != input_count or not -len(shapes[0]) <= length_axis < len(shapes[0]):
                    raise ValueError(f"Invalid {path.name} input shapes: {shapes}")
                bucket = shapes[0][length_axis]
                if bucket <= 0 or bucket in self.shapes:
                    raise ValueError(f"Invalid or duplicate {path.name} bucket length: {bucket}")
                self.shapes[bucket] = shapes
            if not self.shapes:
                raise ValueError(f"No bucket variants found in {path.name}")
            self.bucket_lengths = tuple(sorted(self.shapes))
            backend.launch()
        except BaseException:
            backend.dispose()
            raise
        self.backend = backend

    def select_bucket(self, length: int, unit: str) -> int:
        for bucket in self.bucket_lengths:
            if length <= bucket:
                return bucket
        raise ValueError(
            f"{length} {unit} exceed the largest MeloTTS bucket ({self.bucket_lengths[-1]}); shorten the input"
        )

    def infer(self, bucket: int, arrays: list[np.ndarray], output_count: int) -> list[np.ndarray]:
        feed = [
            np.ascontiguousarray(array.reshape(shape), dtype=np.float32)
            for array, shape in zip(arrays, self.shapes[bucket], strict=True)
        ]
        outputs = self.backend.mxq_model.infer(feed)
        if outputs is None or len(outputs) != output_count:
            raise RuntimeError(f"The {bucket}-length MXQ did not return {output_count} outputs")
        return [np.asarray(output, dtype=np.float32) for output in outputs]


def _keep_mask(length: int, bucket: int) -> np.ndarray:
    mask = np.zeros((1, 1, bucket), dtype=np.float32)
    mask[:, :, :length] = 1
    return mask


def _numpy_float32(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


class _PhoneEmbeddings(nn.Module):
    def __init__(self, hps):
        super().__init__()
        channels = hps.model.hidden_channels
        self.emb = nn.Embedding(len(hps.symbols), channels)
        self.tone_emb = nn.Embedding(hps.num_tones, channels)
        self.language_emb = nn.Embedding(hps.num_languages, channels)

    def forward(self, phones, tones, languages):
        return self.emb(phones) + self.tone_emb(tones) + self.language_emb(languages)


class BucketedSynthesizer(nn.Module):
    """Run TRN0/TRN1 once per segment in the smallest compatible bucket; never truncate."""

    def __init__(self, hps, encoder_path: Path, decoder_path: Path):
        super().__init__()
        self.enc_p_sdp_dp = _PhoneEmbeddings(hps)  # State-dict keys in the existing host checkpoint.
        self.hop_length = hps.data.hop_length
        npu_target = dict(
            dev_no=hps.model.dev_no,
            target_device=hps.model.target_device,
            target_cores=[hps.model.target_core],
        )
        self.trn0 = _BucketedMxq(encoder_path, -2, 5, **npu_target)
        try:
            self.trn1 = _BucketedMxq(decoder_path, -1, 2, **npu_target)
        except BaseException:
            self.trn0.backend.dispose()
            raise

    def infer(self, x, x_lengths, sid, tone, language, bert, ja_bert, *, sdp_ratio, noise_scale,
              noise_scale_w, length_scale, rng: np.random.Generator | None = None) -> tuple[torch.Tensor]:
        if x.shape[0] != 1 or x_lengths.numel() != 1 or x_lengths.item() != x.shape[1]:
            raise ValueError("Bundled MeloTTS requires one unpadded sequence")
        if sid.item() != 0 or sdp_ratio != 0.2:
            raise ValueError("Bundled MeloTTS MXQs require speaker 0 and sdp_ratio=0.2")
        phones = x.shape[1]
        phone_bucket = self.trn0.select_bucket(phones, "phones")
        rng = np.random.default_rng() if rng is None else rng
        sdp_noise = rng.standard_normal((1, 2, phones), dtype=np.float32) * np.float32(noise_scale_w)
        pad_phones = ((0, 0), (0, phone_bucket - phones), (0, 0))
        # Positional inputs: phone_tone_lang_emb, ja_bert, pad_keep, sdp_z0, sdp_z1.
        trn0_outputs = self.trn0.infer(phone_bucket, [
            np.pad(_numpy_float32(self.enc_p_sdp_dp(x, tone, language)), pad_phones),
            np.pad(_numpy_float32(ja_bert).transpose(0, 2, 1), pad_phones),
            _keep_mask(phones, phone_bucket),
            np.pad(sdp_noise[:, 0:1].transpose(0, 2, 1), pad_phones),
            np.pad(sdp_noise[:, 1:2].transpose(0, 2, 1), pad_phones),
        ], 3)
        m_p, logs_p, logw = [output.reshape(1, phone_bucket, -1).transpose(0, 2, 1) for output in trn0_outputs]
        with np.errstate(over="ignore"):
            duration = np.ceil(np.exp(logw[0, 0, :phones]) * length_scale)
        if not np.all(np.isfinite(duration)):
            raise ValueError("Bundled MeloTTS duration is not finite; shorten the input or raise speed")
        frames = int(duration.sum(dtype=np.float64))
        if frames < 1:
            raise ValueError("Bundled MeloTTS duration has no frames; lower speed")
        frame_bucket = self.trn1.select_bucket(frames, "frames")
        duration = duration.astype(np.int64)
        mean = np.repeat(m_p[:, :, :phones], duration, axis=2)
        logs = np.repeat(logs_p[:, :, :phones], duration, axis=2)
        z_p = mean + rng.standard_normal(mean.shape, dtype=np.float32) * np.exp(logs) * np.float32(noise_scale)
        # Positional inputs: z_p (without a host-side channel split), pad_keep.
        waveform, = self.trn1.infer(frame_bucket, [
            np.pad(z_p, ((0, 0), (0, 0), (0, frame_bucket - frames))),
            _keep_mask(frames, frame_bucket),
        ], 1)
        audio = waveform.reshape(-1)[:frames * self.hop_length]
        if audio.size != frames * self.hop_length or not np.all(np.isfinite(audio)):
            raise RuntimeError("The decoder MXQ returned invalid audio")
        return (torch.from_numpy(audio.copy()).view(1, 1, -1),)

    def launch(self) -> None:
        self.trn0.backend.launch()
        self.trn1.backend.launch()

    def dispose(self) -> None:
        self.trn0.backend.dispose()
        self.trn1.backend.dispose()
