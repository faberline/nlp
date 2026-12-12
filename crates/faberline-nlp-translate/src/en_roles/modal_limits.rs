//! English limits on activities and permission for specific objects.

mod card;
mod equipment;
mod stay;
mod vehicle;

use crate::lock::SpanLockTable;

pub(crate) fn translate(source: &str, locks: &SpanLockTable) -> Option<String> {
    if !locks.is_empty() || source.len() > 512 || source.contains(['\r', '\n', '\t', '"', '“', '”'])
    {
        return None;
    }
    stay::translate(source)
        .or_else(|| vehicle::translate(source))
        .or_else(|| equipment::translate(source))
        .or_else(|| card::translate(source))
}
