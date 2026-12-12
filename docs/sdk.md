# Rust SDK

This repository ships two artifacts from each release tag:

| Artifact | What it is | Where to get it |
|---|---|---|
| Binary | The `nlp` command | The assets of the GitHub release. See [releases/cpu-cli.md](releases/cpu-cli.md). |
| SDK | The Rust library crates | A Cargo git dependency on the release tag. This page. |

The crates are not on crates.io. Each crate has `publish = false`.

## Add the dependency

Pin a release tag. Use the same tag for every crate from this repository.

```toml
[dependencies]
faberline-nlp = { git = "https://github.com/faberline/nlp", tag = "v0.1.10" }
faberline-nlp-translate = { git = "https://github.com/faberline/nlp", tag = "v0.1.10" }
```

Cargo records the commit of the tag in your `Cargo.lock`. Commit that file so each build uses the same source.

To move to a newer release, change the tag in every entry and build again.

## Crates

| Crate | Purpose | Main entry points |
|---|---|---|
| `faberline-nlp` | Text analysis and the embedded dictionary | `doc::analyze_document`, `analyze`, `timeline::build` |
| `faberline-nlp-narrative` | Narrative event graph over `nlp.doc.v1` | `analyze_chapter_narrative` |
| `faberline-nlp-translate` | Offline translation over `nlp.doc.v1` | `analyze_and_translate`, `translate_document` |

`faberline-nlp-cli` builds the `nlp` command. It is not part of the SDK.

The output formats are in [doc-v1.md](doc-v1.md), [narrative-v1.md](narrative-v1.md) and [translate-v1.md](translate-v1.md).

## Example

```rust
use faberline_nlp::doc::model::Backend;
use faberline_nlp::doc::{Options, analyze_document};
use faberline_nlp_translate::{
    TargetVariant, TranslateOptions, TranslationGlossary, analyze_and_translate,
};

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let text = "私は学生です。";

    let doc = analyze_document(text, &Options::default());
    println!("{} tokens", doc.tokens.len());

    let mut options = TranslateOptions::new(TargetVariant::ZhHant);
    options.source_hint = Some(TargetVariant::Ja);
    let translated = analyze_and_translate(
        text,
        &options,
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )?;
    println!("{}", translated.target_text);
    Ok(())
}
```

With `None` for the models directory, the translation uses the rules and the embedded dictionary only. The `Backend` value has no effect in that case.

## Build requirements

- A Rust toolchain that supports edition 2024 (Rust 1.85 or later). CI builds with the current stable toolchain.
- No model files and no network access at run time. The dictionary is compiled into the library when Cargo builds `faberline-nlp`.
- The first build compiles the dictionary from the data in the repository. This takes longer than a normal crate build.

## Cargo features

The default build is CPU only.

| Feature | Crates | Effect |
|---|---|---|
| `onnx` | `faberline-nlp`, `faberline-nlp-narrative`, `faberline-nlp-translate` | Loads caller-supplied ONNX models. |
| `coreml` | the same crates | Loads caller-supplied Core ML models on macOS. |
| `model-tokenizer` | `faberline-nlp` | Adds the model token counter. |
| `narrative` | `faberline-nlp-translate` | On by default. Uses `faberline-nlp-narrative` for speaker and subject hints. |

No production model weights are in the repository or in a release.

## Versions

- The crate version and the release tag are the same number. Tag `v0.1.10` holds version `0.1.10` of every crate.
- The version is below 1.0. A new tag can change the public API. Read the release notes before you change the tag.
- Cargo does not resolve a version range for a git dependency. The tag you write is the version you get.

## The check in CI

`scripts/sdk/consumer_check.sh` makes a new package outside the repository. The package depends on this repository as a git dependency, at the commit under test. The script builds the package and runs it. CI runs this script in the `e2e: sdk consumer` job, so a change that breaks the git dependency fails before merge.

Run it locally on the current commit:

```sh
scripts/sdk/consumer_check.sh
```

The script tests the commit at `HEAD`. It does not see changes that are not committed.
