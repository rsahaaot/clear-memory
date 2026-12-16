#!/usr/bin/env bash
# Downloads the public datasets used by the experiments into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/meme data/tensortrust
curl -L -o data/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
curl -L -o data/longmemeval_s_cleaned.json https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
curl -L -o data/meme/meme_nofiller.json https://huggingface.co/datasets/meme-benchmark/MEME/resolve/main/meme_nofiller.json
curl -L -o data/tensortrust/hijacking_robustness_dataset.jsonl https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/main/benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl
[ -d data/bemula-benchmark ] || git clone --depth 1 https://github.com/Nboxff/bemula-benchmark data/bemula-benchmark
echo "PAWS is loaded on demand through the Hugging Face datasets library."
