use std::path::Path;

use anyhow::{Result, ensure};

use super::{ComputeUnits, runtime::Model, tokenizer::ModelTokenizer};

const CONTEXT: usize = 256;
const DIMENSIONS: usize = 384;

/// A search result. Higher scores indicate a closer match.
#[derive(Debug)]
pub struct SearchHit<'a> {
    pub id: &'a str,
    pub text: &'a str,
    pub score: f32,
}

struct Passage {
    id: String,
    text: String,
    vector: Vec<f32>,
}

/// An in-memory passage index. English and both Chinese locales can share one
/// index. Each search compares its query with every stored passage.
pub struct SemanticIndex {
    model: Model,
    tokenizer: ModelTokenizer,
    passages: Vec<Passage>,
}

impl SemanticIndex {
    /// Load the multilingual E5 model and its tokenizer from the asset directory.
    pub fn load(assets: &Path, units: ComputeUnits) -> Result<Self> {
        let model = Model::load(&assets.join("e5.mlmodelc"), units)?;
        let tokenizer = ModelTokenizer::load(assets.join("e5-tokenizer.json"), "<pad>", CONTEXT)?;
        Ok(Self {
            model,
            tokenizer,
            passages: Vec::new(),
        })
    }

    /// Insert a passage or replace the passage with the same ID. Overlong
    /// passages return an error. A failed insert leaves the index unchanged.
    pub fn insert(&mut self, id: &str, text: &str) -> Result<()> {
        ensure!(!id.trim().is_empty(), "empty passage ID");
        let vector = self.encode("passage: ", text)?;
        if let Some(passage) = self.passages.iter_mut().find(|passage| passage.id == id) {
            passage.text = text.to_owned();
            passage.vector = vector;
        } else {
            self.passages.push(Passage {
                id: id.to_owned(),
                text: text.to_owned(),
                vector,
            });
        }
        Ok(())
    }

    /// Return the closest passages. Ties keep insertion order.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit<'_>>> {
        let query = self.encode("query: ", query)?;
        let mut hits: Vec<_> = self
            .passages
            .iter()
            .map(|passage| SearchHit {
                id: &passage.id,
                text: &passage.text,
                score: query
                    .iter()
                    .zip(&passage.vector)
                    .map(|(left, right)| left * right)
                    .sum(),
            })
            .collect();
        hits.sort_by(|left, right| right.score.total_cmp(&left.score));
        hits.truncate(limit);
        Ok(hits)
    }

    fn encode(&self, prefix: &str, text: &str) -> Result<Vec<f32>> {
        ensure!(!text.trim().is_empty(), "empty search text");
        let encoded = self.tokenizer.encode(&format!("{prefix}{text}"))?;
        let mut vector = self
            .model
            .predict(&encoded.ids, &encoded.mask, DIMENSIONS)?;
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        ensure!(norm.is_finite() && norm > 0.0, "invalid search vector norm");
        vector.iter_mut().for_each(|value| *value /= norm);
        Ok(vector)
    }
}
