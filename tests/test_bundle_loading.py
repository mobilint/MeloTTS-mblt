"""Hardware-free checks that a ``bucketed-v1`` bundle is loaded from what its config declares."""

import json
from pathlib import Path

import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

from melotts_mblt import api as melo_api
from melotts_mblt import bucketed_synthesizer, download_utils
from melotts_mblt.api import TTS

LEGACY_MODEL = {"target_core": "0:0", "encoder_mxq_path": "encoder.mxq", "decoder_mxq_path": "decoder.mxq"}
BUNDLE_MODEL = {
    "target_core": "0:0",
    "encoder_mxq_path": "trn0.mxq",
    "decoder_mxq_path": "trn1.mxq",
    "mxq_layout": "bucketed-v1",
    "bert_mxq_path": "bert.mxq",
    "bert_subfolder": "bert",
}


def _write_config(directory: Path, model: dict, **top_level) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "train": {"segment_size": 16384},
        "data": {"sampling_rate": 44100, "filter_length": 2048, "hop_length": 512, "add_blank": True},
        "model": model,
        "num_languages": 10,
        "num_tones": 16,
        "symbols": ["_"],
        **top_level,
    }
    path = directory / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("language", "target_device", "published", "expected_repo_id"),
    [
        ("EN_NEWEST", None, True, "mobilint/MeloTTS-English-v3-aries-rb"),
        ("KR", None, True, "mobilint/MeloTTS-Korean-aries-rb"),
        ("KR", "aries-rb", False, "mobilint/MeloTTS-Korean"),
        ("KR", "regulus-rb", True, "mobilint/MeloTTS-Korean"),
    ],
)
def test_config_comes_from_the_language_bundle_repository_or_its_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, language, target_device, published, expected_repo_id
) -> None:
    def fake_download(repo_id, filename, **_kwargs):
        bundle = repo_id.endswith("-aries-rb")
        if bundle and not published:
            raise RepositoryNotFoundError.__new__(RepositoryNotFoundError)
        model = BUNDLE_MODEL if bundle else {**LEGACY_MODEL, "bert_model_id": "bert"}
        return str(_write_config(tmp_path / repo_id / "snapshots" / "revision", model))

    monkeypatch.setattr(download_utils, "hf_hub_download", fake_download)
    hps = download_utils.load_or_download_config(language, target_device=target_device)

    config_source = getattr(hps, "config_source", None)
    assert (config_source.repo_id if config_source else "mobilint/MeloTTS-Korean") == expected_repo_id
    assert hps.model.mxq_layout == ("bucketed-v1" if expected_repo_id.endswith("-aries-rb") else None)


@pytest.mark.parametrize("legacy_cached", [True, False])
def test_unreachable_hub_loads_only_an_already_cached_legacy_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy_cached
) -> None:
    requests = []

    def fake_download(repo_id, filename, *, local_files_only=False, **_kwargs):
        requests.append((repo_id, local_files_only))
        if repo_id.endswith("-aries-rb"):
            raise LocalEntryNotFoundError("the bundle is not cached and the Hub is unreachable")
        if not legacy_cached:
            raise LocalEntryNotFoundError("the legacy model is not cached")
        legacy_model = {**LEGACY_MODEL, "bert_model_id": "bert"}
        return str(_write_config(tmp_path / repo_id / "snapshots" / "revision", legacy_model))

    monkeypatch.setattr(download_utils, "hf_hub_download", fake_download)
    if legacy_cached:
        with pytest.warns(UserWarning, match="mobilint/MeloTTS-Korean-aries-rb"):
            hps = download_utils.load_or_download_config("KR")
        assert getattr(hps, "config_source", None) is None
        assert hps.model.mxq_layout is None
    else:
        with pytest.raises(LocalEntryNotFoundError, match="the bundle is not cached"):
            download_utils.load_or_download_config("KR")
    assert requests == [("mobilint/MeloTTS-Korean-aries-rb", False), ("mobilint/MeloTTS-Korean", True)]


@pytest.fixture
def korean_bundle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A local Korean bundle whose BERT ships no ``tokenizer.json``, with the NPU parts replaced by fakes."""
    from transformers_mblt.models.bert import modeling_bert

    loaded: dict = {}
    bert_files = ["config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt"]
    for name in ["bert.mxq", "trn0.mxq", "trn1.mxq", *(f"bert/{name}" for name in bert_files)]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    torch.save({"model": {}}, tmp_path / "checkpoint.pth")

    class FakeModule:
        def load_state_dict(self, state_dict, strict: bool) -> None:
            pass

        def to(self, device):
            return self

        def eval(self):
            return self

        def dispose(self) -> None:
            pass

    class FakeSynthesizer(FakeModule):
        def __init__(self, hps, encoder_path, decoder_path) -> None:
            loaded["synthesizer_paths"] = (encoder_path, decoder_path)

    class FakeBert(FakeModule):
        @classmethod
        def from_pretrained(cls, directory, **kwargs):
            loaded["bert"] = (directory, kwargs)
            return cls(), {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": []}

    monkeypatch.setattr(bucketed_synthesizer, "BucketedSynthesizer", FakeSynthesizer)
    monkeypatch.setattr(modeling_bert, "MobilintBertEmbeddingModel", FakeBert)
    monkeypatch.setattr(melo_api.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())

    def load(language: str, /, **top_level) -> TTS:
        config_path = _write_config(tmp_path, {**BUNDLE_MODEL, "bert_files": bert_files}, **top_level)
        return TTS(language=language, device="cpu", config_path=str(config_path))

    return load, loaded, tmp_path


def test_local_korean_bundle_loads_with_its_declared_bert_files(korean_bundle) -> None:
    load, loaded, directory = korean_bundle
    tts = load("KR", language="KR")

    assert tts.language == "KR"
    assert loaded["synthesizer_paths"] == (directory / "trn0.mxq", directory / "trn1.mxq")
    bert_directory, bert_kwargs = loaded["bert"]
    assert bert_directory == str(directory / "bert")
    assert (bert_kwargs["mxq_path"], bert_kwargs["target_device"]) == (str(directory / "bert.mxq"), "aries-rb")


@pytest.mark.parametrize(
    ("language", "tts_kwargs", "declared", "error"),
    [
        ("EN_NEWEST", {}, {"language": "KR"}, "is for language KR"),
        ("KR", {"target_device": "regulus-rb"}, {}, "runs on aries-rb"),
        ("JP", {}, {}, "no text front end"),
    ],
)
def test_bundle_rejects_a_request_its_config_does_not_cover(korean_bundle, language, tts_kwargs, declared, error):
    load, loaded, directory = korean_bundle
    config_path = _write_config(directory, {**BUNDLE_MODEL}, **declared)
    with pytest.raises(ValueError, match=error):
        TTS(language=language, device="cpu", config_path=str(config_path), **tts_kwargs)
    assert not loaded
