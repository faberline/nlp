use std::{collections::BTreeMap, fs, ops::Range, path::Path};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const WIDTH: usize = 160;
const STRIDE: usize = 80;
const QUERY_PREFIX: &str = "为这个句子生成表示以用于检索相关文章：";

#[derive(Deserialize)]
struct Gold {
    version: u32,
    chapters: BTreeMap<u32, Chapter>,
    events: Vec<Event>,
}

#[derive(Deserialize)]
struct Chapter {
    sha256: String,
    lines: [usize; 2],
}

#[derive(Deserialize)]
struct Event {
    id: String,
    label: String,
    chapter: u32,
    span: [usize; 2],
}

pub struct Window {
    pub chapter: u32,
    pub span: Range<usize>,
    pub text: String,
}

pub struct Query {
    pub id: String,
    pub chapter: u32,
    pub midpoint: usize,
    pub text: String,
}

pub struct Sample {
    pub gold_sha256: String,
    pub windows: Vec<Window>,
    pub queries: Vec<Query>,
}

impl Sample {
    pub fn load(corpus: &Path, gold_path: &Path) -> Result<Self> {
        let gold_bytes = fs::read(gold_path)?;
        let gold: Gold = serde_json::from_slice(&gold_bytes)?;
        ensure!(
            gold.version == 1 && !gold.events.is_empty(),
            "unsupported AVL sample"
        );
        let mut windows = Vec::new();
        let mut bounds = BTreeMap::new();
        for (chapter, spec) in gold.chapters {
            let path = corpus.join(format!("chapters/{chapter:04}.txt"));
            let text =
                fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
            ensure!(
                digest(text.as_bytes()) == spec.sha256,
                "chapter {chapter} hash mismatch"
            );
            let [first, last] = spec.lines;
            let mut line_offsets = vec![0];
            for line in text.split_inclusive('\n') {
                line_offsets.push(line_offsets.last().unwrap() + line.chars().count());
            }
            ensure!(
                first > 0 && first <= last && last < line_offsets.len(),
                "invalid chapter window"
            );
            let start = line_offsets[first - 1];
            let end = line_offsets[last];
            let offsets: Vec<_> = text
                .char_indices()
                .map(|(byte, _)| byte)
                .chain([text.len()])
                .collect();
            bounds.insert(chapter, start..end);
            for start in (start..end).step_by(STRIDE) {
                let stop = (start + WIDTH).min(end);
                windows.push(Window {
                    chapter,
                    span: start..stop,
                    text: text[offsets[start]..offsets[stop]].to_owned(),
                });
                if stop == end {
                    break;
                }
            }
        }
        let queries = gold
            .events
            .into_iter()
            .map(|event| {
                let bound = bounds.get(&event.chapter).context("missing gold chapter")?;
                let [start, end] = event.span;
                ensure!(
                    bound.start <= start && start < end && end <= bound.end,
                    "invalid gold span for {}",
                    event.id
                );
                Ok(Query {
                    id: event.id,
                    chapter: event.chapter,
                    midpoint: start + (end - start) / 2,
                    text: format!("{QUERY_PREFIX}{}", event.label),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            gold_sha256: digest(&gold_bytes),
            windows,
            queries,
        })
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
