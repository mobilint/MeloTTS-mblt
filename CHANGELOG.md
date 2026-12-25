# Changelog

## Unreleased

- Reduce host-side latency of NPU speech synthesis for English and Korean. Sentence splitting and the synthesized
  audio are unchanged.

## 0.1.1

- Load a `bucketed-v1` bundle of any language with a text front end (English, Korean) from what its config declares:
  the target device, an optional `language`, and an optional `model.bert_files` list of host BERT files.
- On `aries-rb`, `KR` prefers the `mobilint/MeloTTS-Korean-aries-rb` bundle once it is published and otherwise keeps
  using `mobilint/MeloTTS-Korean`.
- When a bundle is not cached and the Hub is unreachable, load an already cached legacy model with a warning instead
  of failing (English and Korean).

## 0.1.0

Unreleased.

- Support the English `aries-rb` bundle with embedded BERT and bucketed synthesis MXQs without Hub remote code.
- Keep the existing English and Korean model loaders as legacy paths.
- Read synthesis bucket sizes and limits from the loaded MXQ variants instead of requiring fixed sizes.

## 0.0.0

### Added

- Initial standalone release, extracted from `mblt-model-zoo` 2.11.0 (`mblt_model_zoo.MeloTTS`, `origin/master`
  `083b5d6`). The `TTS` API, NPU-backed synthesizer, and English/Korean text processing are carried over under the
  `melotts_mblt` namespace (`from mblt_model_zoo.MeloTTS.api import TTS` → `from melotts_mblt import TTS`).
- `melotts-mblt` command with `tts` (the Click MeloTTS CLI), `ui` (the Gradio WebUI), and `download` (NLTK tagger and
  UniDic dictionary). These replace `mblt-model-zoo melo` / `melotts`, `mblt-model-zoo melo-ui`, and
  `mblt-melotts-download`.
- `import melotts_mblt` is lazy; `TTS` loads `torch` and `transformers` on first access.

### Changed

- The NPU backend comes from the required `mblt-npu-python>=0.1.0` dependency, and the Mobilint BERT prosody encoder
  from the required `transformers-mblt>=0.0.0` dependency. The text-processing and UI packages that were the Model Zoo
  `MeloTTS` extra are now required dependencies.
- Python examples pass `trust_remote_code=True`, which the Mobilint BERT encoder needs; the CLI and WebUI already did.
- Install hints and CLI help now point to `melotts-mblt`.

### Licensing

- The MeloTTS-derived code keeps MyShell.ai's MIT license (`melotts_mblt/LICENSE`, shipped in the wheel); Mobilint
  code is BSD-3-Clause. The project license is declared as `BSD-3-Clause AND MIT`.
