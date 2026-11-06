# Core ML AVL evidence retrieval

This prototype runs a Chinese text encoder on macOS. Rust loads the Core ML model, prepares input tensors, ranks source windows and scores the results. Python is used once to export the model.

The sample is AVL's frozen reconstruction gold file. Each query is the annotated event description. Candidates are 160 Unicode characters long, with a stride of 80, inside the labelled range of the same chapter. A hit is a window that covers the midpoint of the annotated span. Top 1, top 5 and mean reciprocal rank measure evidence retrieval for known events. The benchmark requires the original chapter bytes and checks their SHA-256 hashes before use.

## Prepare the model

Run these commands from the NLP repository. Set `AVL_CORPUS` to the directory with `chapters/`, and set `AVL_GOLD` to AVL's `native/tests/reconstruct_gold.json`.

```sh
bench=$(mktemp -d -t coreml-avl)
uv venv --python 3.12 "$bench/venv"
uv pip install --python "$bench/venv/bin/python" \
  torch==2.7.0 transformers==4.52.4 coremltools==9.0 numpy==1.26.4
mkdir "$bench/bge"
revision=7999e1d3359715c523056ef9478215996d62a620
for file in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  curl -fLsS "https://huggingface.co/BAAI/bge-small-zh-v1.5/resolve/$revision/$file" -o "$bench/bge/$file"
done
"$bench/venv/bin/python" tools/coreml-avl/export_bge.py "$bench/bge" "$bench/bge.mlpackage"
xcrun coremlcompiler compile "$bench/bge.mlpackage" "$bench"

export CARGO_TARGET_DIR="$bench/target"
cargo build --release --locked --manifest-path tools/coreml-avl/Cargo.toml
for mode in cpu ane gpu; do
  "$bench/target/release/coreml-avl" "$mode" "$bench/bge.mlmodelc" \
    "$bench/bge/tokenizer.json" "$AVL_CORPUS" "$AVL_GOLD" 5 > "$bench/$mode.json"
done
```

The modes request Core ML's CPU only, CPU and Neural Engine, or CPU and GPU settings. The benchmark warms up with ten predictions. It reports model load time, prediction latency and time per full round. The round includes embedding extraction and ranking. It starts after tokenization and input preparation.

Record hardware use separately from timing. The Core ML trace shows the compute units used during prediction.

```sh
xcrun xctrace record --template 'Core ML' --output "$bench/ane.trace" --launch -- \
  "$bench/target/release/coreml-avl" ane "$bench/bge.mlmodelc" \
  "$bench/bge/tokenizer.json" "$AVL_CORPUS" "$AVL_GOLD" 1
xcrun xctrace export --input "$bench/ane.trace" --toc
```

Use the same command with `gpu` and a separate trace path to inspect GPU use.

## Measured on an M1 Max

macOS 26.5.2, Rust 1.96.1, and the pinned BGE model above. The sample had
159 source windows and 26 queries. Each mode ran five rounds after warmup.
The recorded run used the AVL gold file with SHA-256
`f04dae4262ec134fbc925a8467ca9284b716d3ae2053e1886c640b5db1b8fad9`.

| Mode | Prediction p50 | Prediction p95 | Top 1 | Top 5 |
| --- | ---: | ---: | ---: | ---: |
| CPU only | 3.39 ms | 3.49 ms | 12/26 | 24/26 |
| CPU and ANE | 1.42 ms | 2.01 ms | 12/26 | 23/26 |
| CPU and GPU | 2.10 ms | 5.79 ms | 12/26 | 24/26 |

The three modes chose the same first window for all 26 queries. In the
separate hardware traces, ANE recorded active prediction intervals for the
model. Metal recorded MPSGraph compute commands for the Rust process.
