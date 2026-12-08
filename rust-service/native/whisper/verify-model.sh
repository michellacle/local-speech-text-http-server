#!/usr/bin/env bash
# Verify all offline files before configuring the server to use this snapshot.
set -euo pipefail
cd -- "${1:?path to the offline large-v3 snapshot (edaa852ec7e145841d8ffdb056a99866b5f0a478)}"
sha256sum --check --strict <<'CHECKSUMS'
69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1  model.bin
a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9  config.json
7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711  preprocessor_config.json
6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca  tokenizer.json
c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1  vocabulary.json
CHECKSUMS
