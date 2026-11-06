use std::{collections::HashMap, fs, ops::Range, path::Path};

use anyhow::{Context, Result, ensure};
use objc2::{AnyThread, rc::autoreleasepool};
use objc2_foundation::{NSArray, NSRange, NSString};
use objc2_natural_language::{
    NLLanguageEnglish, NLTagSchemeLexicalClass, NLTagger, NLTaggerOptions, NLTokenUnit,
};

use super::{ComputeUnits, runtime::Model, tokenizer::ModelTokenizer};
use crate::text::{Analyzer, Locale, Sentence};

const CONTEXT: usize = 512;

/// One model label and its location in the original UTF-8 input.
#[derive(Debug, PartialEq, Eq)]
pub struct TaggedSpan<'a> {
    pub text: &'a str,
    pub bytes: Range<usize>,
    pub label: String,
}

impl<'a> TaggedSpan<'a> {
    fn new(source: &'a str, bytes: Range<usize>, label: &str) -> Self {
        Self {
            text: &source[bytes.clone()],
            bytes,
            label: label.to_owned(),
        }
    }
}

/// Part-of-speech and named-entity labels, in source order.
#[derive(Debug, Default)]
pub struct Tags<'a> {
    pub parts_of_speech: Vec<TaggedSpan<'a>>,
    pub entities: Vec<TaggedSpan<'a>>,
}

/// Reuse the models and sentence analyzer for one locale.
pub struct Tagger {
    analyzer: Analyzer,
    pos: Option<ChinesePos>,
    ner: Classifier,
    ner_tokenizer: ModelTokenizer,
}

impl Tagger {
    pub fn load(locale: Locale, assets: &Path, units: ComputeUnits) -> Result<Self> {
        let analyzer = Analyzer::new(locale)?;
        let pos = (locale != Locale::English)
            .then(|| ChinesePos::load(assets, units))
            .transpose()?;
        let ner = Classifier::load(assets, units, "ner")?;
        let ner_tokenizer =
            ModelTokenizer::load(assets.join("ner-tokenizer.json"), "[PAD]", CONTEXT)?;
        Ok(Self {
            analyzer,
            pos,
            ner,
            ner_tokenizer,
        })
    }

    /// Tag each sentence. Sentences beyond a model's input limit return an error.
    /// Part-of-speech labels use the native Apple or CKIP label set.
    pub fn tag<'a>(&self, source: &'a str) -> Result<Tags<'a>> {
        let mut result = Tags::default();
        if self.pos.is_none() && !source.trim().is_empty() {
            result.parts_of_speech = english_pos(source)?;
        }
        for sentence in self.analyzer.analyze(source) {
            if let Some(pos) = &self.pos {
                pos.tag(source, &sentence, &mut result.parts_of_speech)?;
            }
            let encoded = self.ner_tokenizer.encode(sentence.text).with_context(|| {
                format!("encode entity sentence at byte {}", sentence.bytes.start)
            })?;
            let labels = self.ner.labels(&encoded.ids, &encoded.mask)?;
            let pieces = encoded
                .encoding
                .get_offsets()
                .iter()
                .copied()
                .zip(labels)
                .filter(|((start, end), _)| start < end);
            for (bytes, label) in entities(pieces) {
                let base = sentence.bytes.start;
                result.entities.push(TaggedSpan::new(
                    source,
                    base + bytes.start..base + bytes.end,
                    label,
                ));
            }
        }
        Ok(result)
    }
}

fn entities<'a>(
    pieces: impl IntoIterator<Item = ((usize, usize), &'a str)>,
) -> Vec<(Range<usize>, &'a str)> {
    let mut spans = Vec::new();
    let mut current: Option<(Range<usize>, &str)> = None;
    for ((start, end), label) in pieces {
        let tag = label.split_once('-');
        if let Some((bytes, kind)) = &mut current
            && tag == Some(("I", *kind))
        {
            bytes.end = end;
            continue;
        }
        spans.extend(current.take());
        if let Some(("B", kind)) = tag {
            current = Some((start..end, kind));
        }
    }
    spans.extend(current);
    spans
}

struct Classifier {
    model: Model,
    labels: Vec<String>,
}

impl Classifier {
    fn load(assets: &Path, units: ComputeUnits, kind: &str) -> Result<Self> {
        let model = Model::load(&assets.join(format!("{kind}.mlmodelc")), units)?;
        let path = assets.join(format!("{kind}-labels.json"));
        let labels: Vec<String> = serde_json::from_slice(
            &fs::read(&path).with_context(|| format!("read {}", path.display()))?,
        )?;
        ensure!(!labels.is_empty(), "missing {kind} labels");
        Ok(Self { model, labels })
    }

    fn labels(&self, ids: &[i32], mask: &[i32]) -> Result<Vec<&str>> {
        let values = self
            .model
            .predict(ids, mask, ids.len() * self.labels.len())?;
        Ok(values
            .chunks_exact(self.labels.len())
            .zip(mask)
            .take_while(|(_, bit)| **bit != 0)
            .map(|(row, _)| {
                let mut best = 0;
                for (index, &score) in row.iter().enumerate().skip(1) {
                    if score > row[best] {
                        best = index;
                    }
                }
                self.labels[best].as_str()
            })
            .collect())
    }
}

struct ChinesePos {
    classifier: Classifier,
    characters: HashMap<char, i32>,
    special: [i32; 4],
}

impl ChinesePos {
    fn load(assets: &Path, units: ComputeUnits) -> Result<Self> {
        let classifier = Classifier::load(assets, units, "pos")?;
        let vocab =
            fs::read_to_string(assets.join("pos-vocab.txt")).context("read CKIP vocabulary")?;
        let vocab: HashMap<_, _> = vocab
            .lines()
            .enumerate()
            .map(|(id, token)| (token, id as i32))
            .collect();
        let special = ["[CLS]", "[SEP]", "[PAD]", "[UNK]"].map(|key| vocab.get(key).copied());
        let [Some(cls), Some(sep), Some(pad), Some(unk)] = special else {
            anyhow::bail!("CKIP vocabulary is missing special tokens");
        };
        let characters = vocab
            .into_iter()
            .filter_map(|(text, id)| {
                let mut chars = text.chars();
                let first = chars.next()?;
                chars.next().is_none().then_some((first, id))
            })
            .collect();
        Ok(Self {
            classifier,
            characters,
            special: [cls, sep, pad, unk],
        })
    }

    fn tag<'a>(
        &self,
        source: &'a str,
        sentence: &Sentence<'a>,
        output: &mut Vec<TaggedSpan<'a>>,
    ) -> Result<()> {
        let [cls, sep, pad, unk] = self.special;
        let mut ids = vec![cls];
        let mut starts = Vec::new();
        for word in &sentence.tokens {
            starts.push(ids.len());
            ids.extend(
                word.text
                    .chars()
                    .map(|ch| self.characters.get(&ch).copied().unwrap_or(unk)),
            );
        }
        ids.push(sep);
        ensure!(
            ids.len() <= CONTEXT,
            "part-of-speech sentence at byte {} exceeds {CONTEXT} model tokens",
            sentence.bytes.start
        );
        let mut mask = vec![1; ids.len()];
        mask.resize(CONTEXT, 0);
        ids.resize(CONTEXT, pad);
        let labels = self.classifier.labels(&ids, &mask)?;
        for (word, index) in sentence.tokens.iter().zip(starts) {
            output.push(TaggedSpan::new(source, word.bytes.clone(), labels[index]));
        }
        Ok(())
    }
}

fn english_pos(source: &str) -> Result<Vec<TaggedSpan<'_>>> {
    autoreleasepool(|_| {
        let text = NSString::from_str(source);
        // Apple uses UTF-16 indices. An index inside a surrogate pair is invalid.
        let mut offsets = vec![Some(0)];
        for (start, ch) in source.char_indices() {
            if ch.len_utf16() == 2 {
                offsets.push(None);
            }
            offsets.push(Some(start + ch.len_utf8()));
        }
        let range = NSRange::new(0, offsets.len() - 1);
        let mut token_ranges = None;
        // All objects live through the call. The range spans the complete NSString.
        let labels = unsafe {
            let scheme = NLTagSchemeLexicalClass.context("Apple lexical tags are unavailable")?;
            let language = NLLanguageEnglish.context("Apple English tags are unavailable")?;
            let schemes = NSArray::from_slice(&[scheme]);
            let tagger = NLTagger::initWithTagSchemes(NLTagger::alloc(), &schemes);
            tagger.setString(Some(&text));
            tagger.setLanguage_range(language, range);
            tagger.tagsInRange_unit_scheme_options_tokenRanges(
                range,
                NLTokenUnit::Word,
                scheme,
                NLTaggerOptions::OmitWhitespace,
                Some(&mut token_ranges),
            )
        };
        let token_ranges = token_ranges.context("Apple returned no word ranges")?;
        ensure!(
            labels.len() == token_ranges.len(),
            "Apple returned mismatched labels and ranges"
        );
        labels
            .iter()
            .zip(token_ranges.iter())
            .map(|(label, range)| {
                // NLTagger returns NSValue objects containing NSRange values.
                let range = unsafe { range.rangeValue() };
                let start = offsets
                    .get(range.location)
                    .copied()
                    .flatten()
                    .context("invalid word start")?;
                let end = range
                    .location
                    .checked_add(range.length)
                    .and_then(|end| offsets.get(end))
                    .copied()
                    .flatten()
                    .context("invalid word end")?;
                Ok(TaggedSpan::new(source, start..end, &label.to_string()))
            })
            .collect()
    })
}
