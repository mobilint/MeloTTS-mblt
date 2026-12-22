"""Exercise phone and frame boundaries through the host-to-MXQ interface."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from melotts_mblt import bucketed_synthesizer


@pytest.fixture
def synthesize(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, list[np.ndarray]]] = []
    frame_count = 0

    class FakeBackend:
        def __init__(self, mxq_path: str, **_target):
            self.part = Path(mxq_path).stem
            self.mxq_model = self
            # Deliberately use a different inventory from the English bundle, in nonascending order.
            if self.part == "trn0":
                self.variants = [
                    [(1, size, 2), (1, size, 3), (1, 1, size), (1, size, 1), (1, size, 1)] for size in (510, 160, 320)
                ]
            else:
                self.variants = [[(1, 2, size), (1, 1, size)] for size in (2100, 1024, 512, 1536)]

        def create(self):
            pass

        def launch(self):
            pass

        def get_num_model_variants(self):
            return len(self.variants)

        def get_model_variant_handle(self, index):
            return SimpleNamespace(get_model_input_shape=lambda: self.variants[index])

        def infer(self, arrays):
            calls.append((self.part, arrays))
            assert [array.shape for array in arrays] in self.variants
            assert all(array.dtype == np.float32 and array.flags.c_contiguous for array in arrays)
            if self.part == "trn0":
                mask = arrays[2]
                valid = int(mask.sum())
                bucket = mask.shape[-1]
                # Give all valid phones one frame, except the first, which supplies the rest.
                # A non-finite value in the padding must never affect the decoded length.
                logw = np.full((1, bucket, 1), np.inf, dtype=np.float32)
                logw[0, :valid, 0] = 0
                logw[0, 0, 0] = np.log(frame_count - valid + 0.75)
                return [np.ones((1, bucket, 2), dtype=np.float32), np.zeros((1, bucket, 2)), logw]
            bucket = arrays[1].shape[-1]
            return [np.repeat(arrays[1], 4, axis=-1).reshape(1, 1, bucket * 4)]

    monkeypatch.setattr(bucketed_synthesizer, "MobilintNPUBackend", FakeBackend)
    hps = SimpleNamespace(
        model=SimpleNamespace(hidden_channels=2, dev_no=0, target_device="aries-rb", target_core="npu0pe0"),
        data=SimpleNamespace(hop_length=4),
        symbols=["_"],
        num_tones=1,
        num_languages=1,
    )
    model = bucketed_synthesizer.BucketedSynthesizer(hps, Path("trn0.mxq"), Path("trn1.mxq"))

    def run(phones: int, frames: int) -> torch.Tensor:
        nonlocal frame_count
        frame_count = frames
        ids = torch.zeros((1, phones), dtype=torch.long)
        (audio,) = model.infer(
            ids,
            torch.tensor([phones]),
            torch.tensor([0]),
            ids,
            ids,
            None,
            torch.ones(1, 3, phones),
            sdp_ratio=0.2,
            noise_scale=0,
            noise_scale_w=1,
            length_scale=1,
            rng=np.random.default_rng(1),
        )
        return audio

    return run, calls


@pytest.mark.parametrize(
    ("phones", "frames", "phone_bucket", "frame_bucket"),
    [
        (159, 511, 160, 512),
        (160, 512, 160, 512),
        (161, 513, 320, 1024),
        (319, 1023, 320, 1024),
        (320, 1024, 320, 1024),
        (321, 1025, 510, 1536),
        (510, 1536, 510, 1536),
        (510, 1537, 510, 2100),
        (510, 2100, 510, 2100),
    ],
)
def test_bucketed_inference_pads_and_trims_without_dropping_valid_data(
    synthesize,
    phones,
    frames,
    phone_bucket,
    frame_bucket,
):
    run, calls = synthesize
    audio = run(phones, frames)
    (encoder, encoder_feed), (decoder, decoder_feed) = calls
    assert (encoder, decoder) == ("trn0", "trn1")
    assert all(np.count_nonzero(encoder_feed[i][:, phones:]) == 0 for i in (0, 1, 3, 4))
    assert np.all(encoder_feed[1][:, :phones] == 1)
    np.testing.assert_array_equal(encoder_feed[2].ravel(), np.arange(phone_bucket) < phones)
    assert np.all(decoder_feed[0][:, :, :frames] == 1)
    assert np.count_nonzero(decoder_feed[0][:, :, frames:]) == 0
    np.testing.assert_array_equal(decoder_feed[1].ravel(), np.arange(frame_bucket) < frames)
    assert audio.shape == (1, 1, frames * 4)
    assert torch.all(audio == 1)


@pytest.mark.parametrize(
    ("phones", "frames", "error", "called_parts"),
    [(511, 511, r"511 phones.*\(510\)", []), (100, 2101, r"2101 frames.*\(2100\)", ["trn0"])],
)
def test_bucketed_inference_rejects_overflow_before_the_affected_mxq(synthesize, phones, frames, error, called_parts):
    run, calls = synthesize
    with pytest.raises(ValueError, match=error):
        run(phones, frames)
    assert [part for part, _ in calls] == called_parts
