//! Proof-driven entry and transport with written destinations.

mod by_means;
mod entry_examples;
mod passive_destination;

use crate::lock::SpanLockTable;
use faberline_nlp::Span;

use super::nominal_roles::{analyze_english_nominal, realize};
pub use by_means::{TransportByRoles, analyze as analyze_transport_by};
pub use entry_examples::{EntryRoles, analyze as analyze_entry_examples};
pub use passive_destination::{PassiveDestinationRoles, analyze as analyze_passive_destination};

fn nominal_text(source: &str, span: Span) -> Option<String> {
    let group = analyze_english_nominal(source, span)?;
    if group.quantity.is_some() || group.verified_subset.is_some() || !group.joins.is_empty() {
        return None;
    }
    let [phrase] = group.members.as_slice() else {
        return None;
    };
    realize::render(source, phrase).map(|(_, text)| text)
}

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() {
        return None;
    }
    entry_examples::translate(source)
        .or_else(|| passive_destination::translate(source))
        .or_else(|| by_means::translate(source))
}
