#!/usr/bin/env sh
# Builds every rustAI binary in BOTH debug and release. Use --test to run tests + clippy first.
# (The rai client builds on Linux/macOS too; the rustai server targets Windows + Intel NPU.)
set -e
cd "$(dirname "$0")"
if [ "$1" = "--test" ]; then
  cargo test --workspace
  cargo clippy --workspace --all-targets -- -D warnings
fi
echo "==> Debug build";   cargo build --workspace
echo "==> Release build"; cargo build --workspace --release
ls -la target/debug/rustai* target/debug/rai* target/release/rustai* target/release/rai* 2>/dev/null | grep -v '\.d$' || true
