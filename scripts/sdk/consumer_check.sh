#!/usr/bin/env bash
# Check that a package outside this repository can use the SDK as a Cargo git dependency.
#
# Usage: scripts/sdk/consumer_check.sh [<commit>]
#
# The script tests a commit (default: HEAD). It does not see changes that are not committed.
# Set CARGO_TARGET_DIR to keep the build output between runs.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rev="$(git -C "$repo" rev-parse --verify "${1:-HEAD}^{commit}")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

consumer="$work/consumer"
mkdir -p "$consumer/src"
cp "$repo/scripts/sdk/consumer_main.rs" "$consumer/src/main.rs"
# Start from the versions that this repository tests. Cargo keeps each entry that still applies.
cp "$repo/Cargo.lock" "$consumer/Cargo.lock"

cat > "$consumer/Cargo.toml" <<EOF
[package]
name = "nlp-sdk-consumer"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
faberline-nlp = { git = "file://$repo", rev = "$rev" }
faberline-nlp-narrative = { git = "file://$repo", rev = "$rev" }
faberline-nlp-translate = { git = "file://$repo", rev = "$rev" }
EOF

echo "sdk consumer check: commit $rev"
cargo run --release --manifest-path "$consumer/Cargo.toml"
