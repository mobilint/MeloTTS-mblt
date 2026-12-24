import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError

from .utils import get_hparams_from_file

LANG_TO_HF_REPO_ID = {
    "EN_NEWEST": "mobilint/MeloTTS-English-v3",
    "KR": "mobilint/MeloTTS-Korean",
}

# The bundle repository preferred for a (language, target device); the legacy repository above is the fallback.
BUNDLE_HF_REPO_ID = {
    ("EN_NEWEST", "aries-rb"): "mobilint/MeloTTS-English-v3-aries-rb",
    ("KR", "aries-rb"): "mobilint/MeloTTS-Korean-aries-rb",
}
# The host BERT files of a bundle whose config does not declare ``model.bert_files``.
_BUNDLED_BERT_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.txt")


@dataclass(frozen=True)
class _ModelConfigSource:
    directory: Path
    repo_id: str | None = None

    def artifact_path(self, filename: str, *, local_files_only: bool) -> Path:
        relative_path = Path(filename)
        if not relative_path.parts or relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Bundle artifact paths must be relative to the config: {filename!r}")
        if self.repo_id is not None:
            # A Hub config comes from a snapshot. Resolve every bundled artifact at its exact revision.
            return Path(hf_hub_download(
                self.repo_id, filename, revision=self.directory.name, local_files_only=local_files_only
            ))
        path = self.directory / relative_path
        if not path.is_file():
            raise FileNotFoundError(path)
        return path


def load_or_download_config(locale, config_path=None, local_files_only=False, target_device=None):
    language = locale.split("-")[0].upper()
    repo_id = None
    if config_path is None:
        repo_id = LANG_TO_HF_REPO_ID[language]
        bundle_repo_id = BUNDLE_HF_REPO_ID.get((language, target_device or "aries-rb"))
        if bundle_repo_id is not None:
            try:
                config_path = hf_hub_download(bundle_repo_id, "config.json", local_files_only=local_files_only)
            except GatedRepoError:
                raise
            except LocalEntryNotFoundError:
                if not local_files_only:
                    # The Hub is unreachable and the bundle is not cached: only an already cached legacy model loads.
                    try:
                        config_path = hf_hub_download(repo_id, "config.json", local_files_only=True)
                    except LocalEntryNotFoundError:
                        pass
                    if config_path is None:
                        raise
                    warnings.warn(
                        f"Could not reach {bundle_repo_id}; loading the cached legacy model {repo_id} instead.",
                        stacklevel=2,
                    )
            except RepositoryNotFoundError:
                pass  # The bundled model has not been published; use the legacy repository.
            else:
                repo_id = bundle_repo_id
        if config_path is None:
            config_path = hf_hub_download(repo_id, "config.json", local_files_only=local_files_only)
    hps = get_hparams_from_file(config_path)
    if repo_id in BUNDLE_HF_REPO_ID.values() or hps.model.mxq_layout == "bucketed-v1":
        # A newly renamed repository may still serve the legacy config before the bundle is published.
        hps.config_source = _ModelConfigSource(Path(config_path).absolute().parent, repo_id)
    return hps


@dataclass(frozen=True)
class BundledModelPaths:
    checkpoint: Path
    bert_directory: Path
    bert_mxq: Path
    encoder_mxq: Path
    decoder_mxq: Path


def resolve_bundled_model_paths(hps, *, local_files_only, checkpoint_override, encoder_override, decoder_override):
    source = hps.config_source

    def resolve(filename):
        return source.artifact_path(filename, local_files_only=local_files_only)

    # Local path overrides are explicit; a config's relative artifact names are always snapshot-relative.
    def overridden_path(override, filename):
        if override is None:
            return resolve(filename)
        path = Path(override).absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    bert_subfolder = hps.model.bert_subfolder
    for filename in hps.model.bert_files or _BUNDLED_BERT_FILES:
        resolve(f"{bert_subfolder}/{filename}")
    return BundledModelPaths(
        checkpoint=overridden_path(checkpoint_override, "checkpoint.pth"),
        bert_directory=source.directory / bert_subfolder,
        bert_mxq=resolve(hps.model.bert_mxq_path),
        encoder_mxq=overridden_path(encoder_override, hps.model.encoder_mxq_path),
        decoder_mxq=overridden_path(decoder_override, hps.model.decoder_mxq_path),
    )

def load_or_download_model(locale, device, ckpt_path=None, local_files_only=False):
    if ckpt_path is None:
        language = locale.split("-")[0].upper()
        assert language in LANG_TO_HF_REPO_ID
        ckpt_path = hf_hub_download(
            repo_id=LANG_TO_HF_REPO_ID[language],
            filename="checkpoint.pth",
            local_files_only=local_files_only
        )
    return torch.load(ckpt_path, map_location=device)


def resolve_snapshot_mxq(config_source, mxq_path, override, *, local_files_only):
    """Use a legacy MXQ override on disk, or resolve its Hub name beside the selected config."""
    if override is not None and Path(override).is_file():
        return str(Path(override).absolute())
    return str(config_source.artifact_path(mxq_path, local_files_only=local_files_only))


def resolve_local_mxq(repo_id, mxq_path):
    """Resolve ``mxq_path`` to a local file without network access.

    ``mblt_npu.MobilintNPUBackend`` downloads a missing MXQ from the Hub and has no local-only mode, so
    ``local_files_only=True`` callers resolve the file here first: an existing path is returned as-is, otherwise the
    Hugging Face cache is consulted with ``local_files_only=True`` (raising ``LocalEntryNotFoundError`` when absent).
    """
    if mxq_path and os.path.exists(mxq_path):
        return mxq_path
    return hf_hub_download(repo_id=repo_id, filename=mxq_path, local_files_only=True)


def resolve_local_bert_mxq(bert_model_id):
    """Return the cached MXQ path of a Mobilint BERT repository, or ``None`` if its config names none."""
    config_path = hf_hub_download(repo_id=bert_model_id, filename="config.json", local_files_only=True)
    with open(config_path, encoding="utf-8") as f:
        mxq_path = json.load(f).get("mxq_path")
    return resolve_local_mxq(bert_model_id, mxq_path) if mxq_path else None
