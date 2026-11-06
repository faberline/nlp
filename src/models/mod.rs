//! Local model inference on macOS.

mod runtime;
mod search;
mod tags;
mod tokenizer;

pub use objc2_core_ml::MLComputeUnits as ComputeUnits;
pub use search::{SearchHit, SemanticIndex};
pub use tags::{TaggedSpan, Tagger, Tags};
