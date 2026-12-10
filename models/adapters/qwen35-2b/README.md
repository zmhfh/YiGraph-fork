# YiGraph Qwen3.5-2B adapters

This directory contains the three reviewed PEFT adapters used by the ReAct
roles in the current server experiment:

| directory | role | validation selection |
| --- | --- | --- |
| `decision/` | Decision | checkpoint-975, semantic success 86.42% |
| `observer/` | Observer | checkpoint-846, semantic success 99.38% |
| `writer/` | Writer | checkpoint-144, semantic success 93.94% |

All three adapters share the reviewed Qwen3.5-2B base model fingerprint
`68836f46a9b93cac47f9b11513b871a61f631150d9aa85e070b738ef7a6cbee7`.

The default three-role profile routes Binder to the external endpoint.
An opt-in four-role profile and experimental Binder weights are now available; see [binder/README.md](binder/README.md).
The adapter directories contain the PEFT weights and serving metadata; the
base model and tokenizer are selected by the serving configuration.

The `binder/` directory contains the frozen legacy-trained LoRA and its provenance.
Native-interface continuation and acceptance are pending; the original five-question
joint benchmark passed 0/5 end to end. It is not a reviewed native Binder release.

## Reproducible serving

The current validated backend is the small OpenAI-compatible PEFT service in
`scripts/serve_qwen35_adapters.py`. It loads the shared base model once and
keeps the three adapters available under the names `decision`, `observer`,
and `writer`. YiGraph selects one by sending the adapter name in the OpenAI
`model` field; Binder remains on its configured external endpoint.

Install the serving requirements into the same YiGraph environment with
`YIGRAPH_QWEN35_PYTHON=/path/to/yigraph/bin/python
scripts/install_qwen35_adapter_server.sh`. Copy
`config/qwen35-adapters.env.example` to `config/qwen35-adapters.env`, fill in
the base-model path and external-model credentials in the project's original
configuration, then start
`scripts/run_qwen35_adapters.sh`. Run
`scripts/check_qwen35_adapters.py` against the service before starting a
YiGraph evaluation. The environment itself, CUDA libraries, and base model
stay outside the repository; only the versioned setup files, adapter weights,
and serving metadata belong in Git.
