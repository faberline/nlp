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

## Local tagging and semantic search

Enable the `coreml` Cargo feature on macOS 14 or later. Prepare the model assets once. The Rust library runs the models on the Mac.

- `models::Tagger` returns parts of speech and named entities with byte ranges in the original text. Apple Natural Language supplies English part-of-speech labels. Both Chinese locales use the CKIP BERT model, which CKIP trained for Traditional Chinese. Each locale uses its own segmentation.
- The multilingual entity model covers people (`PER`), places (`LOC`), and organizations (`ORG`) across all three locales. The model can also emit date (`DATE`) labels.
- `models::SemanticIndex` uses one multilingual E5 model for queries and passages. Insert passages in any of the three locales into the same index. The index stays in memory and compares every passage with the query.

```rust
use faberline_nlp::{
    models::{ComputeUnits, SemanticIndex, Tagger},
    text::Locale,
};

let assets = std::path::Path::new("/tmp/faberline-nlp-assets");
let tagger = Tagger::load(Locale::ChineseTaiwan, assets, ComputeUnits::CPUOnly)?;
let tags = tagger.tag("馬英九到臺北參加國立臺灣大學的活動。")?;
assert!(tags.entities.iter().any(|span| span.text == "臺北"));

let mut search = SemanticIndex::load(assets, ComputeUnits::CPUOnly)?;
search.insert("backup", "定期備份資料庫可在硬碟故障後還原資料。")?;
let hits = search.search("How can I recover data after a hard drive failure?", 1)?;
assert_eq!(hits[0].id, "backup");
```

Use `ComputeUnits::All` to let Core ML choose the available hardware. Search accepts up to 256 model tokens per query or passage, including the model's prefix and special tokens. Tagging accepts up to 512 model tokens per sentence. Split longer input before calling these methods. An input that exceeds the limit returns an error.

### Prepare the models

Run these commands on a Mac with Xcode and Python 3.12. Python converts the models once. Rust inference uses the generated files directly. The model files are separate from the Git repository.

| Use | Model | License |
| --- | --- | --- |
| Chinese parts of speech | [CKIP BERT base Chinese POS](https://huggingface.co/ckiplab/bert-base-chinese-pos) | GPL-3.0 |
| Named entities | [Davlan multilingual DistilBERT NER](https://huggingface.co/Davlan/distilbert-base-multilingual-cased-ner-hrl) | AFL-3.0 |
| Semantic search | [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) | MIT |

```sh
python3.12 -m venv /tmp/faberline-nlp-export
. /tmp/faberline-nlp-export/bin/activate
python -m pip install coremltools==9.0 torch==2.7.0 transformers==4.52.4 \
  numpy==1.26.4 huggingface-hub==0.36.2

weights=/tmp/faberline-nlp-weights
assets=/tmp/faberline-nlp-assets
hf download ckiplab/bert-base-chinese-pos config.json vocab.txt pytorch_model.bin \
  --revision c3f173670d4793f00ce5d23381cbeffa17e4e197 --local-dir "$weights/pos"
hf download Davlan/distilbert-base-multilingual-cased-ner-hrl \
  config.json vocab.txt special_tokens_map.json tokenizer_config.json model.safetensors \
  --revision d421f57d5b1d36b375408588669e9340f9b11a89 --local-dir "$weights/ner"
hf download intfloat/multilingual-e5-small config.json tokenizer.json model.safetensors \
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 --local-dir "$weights/e5"

for model in pos ner e5; do
  python tools/export_coreml.py "$model" "$weights/$model" "$assets"
  xcrun coremlcompiler compile "$assets/$model.mlpackage" "$assets"
done

NLP_COREML_ASSETS="$assets" cargo test --locked --features coreml --test coreml -- --ignored
```

## Chinese narrative analysis

A Rust library for finding candidate events and ordering them in Chinese narrative text. Results point back to spans in the original text. An end offset is exclusive. Offsets count Unicode scalar values from the start of each input.

Call `analyze` with the source text, its title, and a `Lexicon`. The caller supplies character names, alternate names, places, objects, rank terms, and publisher footer markers. The result includes events, text sections, and items that need review.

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
