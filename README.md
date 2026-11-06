# Faberline NLP

A Rust library for analyzing English and Chinese text.

## Text analysis

Choose a locale when creating a `text::Analyzer`. Reuse the analyzer for documents with the same locale and vocabulary.

| Locale | Tag | Word segmentation |
| --- | --- | --- |
| English | `en` | Unicode word boundaries |
| Taiwan Traditional Chinese | `zh-Hant-TW` | Jieba with a Taiwan vocabulary |
| China Simplified Chinese | `zh-Hans-CN` | Jieba with a mainland China vocabulary |

```rust
use faberline_nlp::text::{Analyzer, Locale, TokenKind};

let analyzer = Analyzer::with_terms(Locale::ChineseTaiwan, &["星際記錄器"])?;
let source = "臺灣團隊使用星際記錄器。";
let sentences = analyzer.analyze(source);
let term = sentences[0].tokens.iter().find(|token| token.text == "星際記錄器").unwrap();
assert_eq!(term.kind, TokenKind::Term);
assert_eq!(&source[term.bytes.clone()], "星際記錄器");
```

Sentence and token ranges use UTF-8 bytes from the start of the original input. They include the start and exclude the end. The analyzer keeps the original spelling and punctuation. It omits whitespace tokens.

The two Chinese locales share Jieba's dictionary and have separate lists of regional terms. Supply extra terms with `with_terms`. Matches are case-sensitive and stay within one sentence. English matches respect word boundaries.

## Chinese narrative analysis

A Rust library for finding candidate events and ordering them in Chinese narrative text. Results point back to spans in the original text. An end offset is exclusive. Offsets count Unicode scalar values from the start of each input.

Call `analyze` with the source text, its title, and a `Lexicon`. The caller supplies character names, alternate names, places, objects, rank terms, and publisher footer markers. The result includes events, text sections, and items that need review.

Use `NarrativeAnalyzer` to use locale-aware sentence breaks and match character names and aliases as whole tokens. Reuse the analyzer across chapters of the same work. It keeps a quote with its speaker tag when the tag immediately follows on the same line. Evidence still uses character offsets into the original input.

```rust
use faberline_nlp::{Lexicon, NarrativeAnalyzer, text::Locale};

let lexicon = Lexicon {
    actors: &[("韓立", "韓立")],
    ..Lexicon::default()
};
let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
let result = analyzer.analyze("「先走！」韓立說道。他抬手。", "");
assert_eq!(result.sections[0].units[0].speaker.as_deref(), Some("韓立"));
```

Call `timeline::build` with the texts and their candidate events. The function sorts the input by document number. Document numbers must be unique. The result includes the original event order, proposed story order, and the source spans for each relation.

AlterVerse Lab is the first consumer. It handles book import, chapter checkpoints, and storyboard exports. It runs the full novel comparison with its local corpus.

## English CNL

Use `cnl::parse` to read English SOM CNL v1. The grammar covers prompt versions 1 through 7. Pass the whole request as a string.

```rust
let source = std::fs::read_to_string("request.cnl")?;
let document = faberline_nlp::cnl::parse(&source)?;
assert_eq!(document.text, source.as_str());
```

The result is a tree of grammar rules. Each node gives its text and a byte range in the original input. A syntax error gives a line and column.

Use `faberline-nlp-cnl` from the `cnl/` directory if you only need the English parser. Call `check_syntax` to check the grammar without building a tree.

Use the [SOM examples](https://github.com/faberline/som/tree/05c63d08275d59ea7110cd8f2b30786070b91968/som-rs/contracts/compiler-v1/examples) for sample requests. SOM still checks the business rules. It builds the DSL and generates the code.

## Model token limits

Enable the `model-tokenizer` Cargo feature to count model tokens or limit the length of model input. A model token is a unit of text in the model's encoding. Reuse the tokenizer across calls.

```rust
use faberline_nlp::tokenizer::TiktokenTokenizer;

let tokenizer = TiktokenTokenizer::cl100k_base().expect("load the cl100k_base encoding");
let input = tokenizer.truncate("hello world", 1);
assert_eq!(tokenizer.count(&input), 1);
```

This module adapts the Mamba AgentKit tokenizer. See [LICENSE-MAMBA](LICENSE-MAMBA).

```sh
cargo test --locked --workspace --all-features
```
