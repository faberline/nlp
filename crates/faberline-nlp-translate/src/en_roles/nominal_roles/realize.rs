//! Reviewed word senses for whole noun phrases in the translation engine.

use super::super::part;
use super::{NominalModifier, NominalModifierKind, NominalPhrase};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::en_roles) enum Meaning {
    Identifier,
    Survey,
    Warning,
    Announcement,
    Institution,
    Information,
    Agency,
    JobEntry,
    Sample,
    Site,
}

pub(in crate::en_roles) fn render(
    source: &str,
    proof: &NominalPhrase,
) -> Option<(Meaning, String)> {
    let (determiner, modifiers) = match proof.modifiers.split_first() {
        Some((first, rest)) if first.kind == NominalModifierKind::Determiner => {
            (Some(part(source, first.span)?.to_ascii_lowercase()), rest)
        }
        _ => (None, proof.modifiers.as_slice()),
    };
    let descriptor = match modifiers {
        [] => None,
        [
            NominalModifier {
                kind: NominalModifierKind::Descriptor,
                span,
            },
        ] => Some(part(source, *span)?.to_ascii_lowercase()),
        _ => return None,
    };
    let head = part(source, proof.head)?.to_ascii_lowercase();
    let (meaning, noun) = match (head.as_str(), descriptor.as_deref()) {
        ("numbers", Some("public law")) => (Meaning::Identifier, "公法編號"),
        ("survey", None) => (Meaning::Survey, "調查"),
        ("warnings", None) => (Meaning::Warning, "警報"),
        ("warnings", Some("e-mailed")) => (Meaning::Warning, "電子郵件警報"),
        ("announcement", Some("vacancy")) => (Meaning::Announcement, "職缺公告"),
        ("announcements", Some("full text vacancy")) => (Meaning::Announcement, "完整的職缺公告"),
        ("information", Some("ses vacancy")) => (Meaning::Information, "高階主管職缺資訊"),
        ("agencies", None) => (Meaning::Agency, "機關"),
        ("entries", Some("job")) => (Meaning::JobEntry, "職務條目"),
        ("samples", None) => (Meaning::Sample, "樣本"),
        ("samples", Some("water-quality")) => (Meaning::Sample, "水質樣本"),
        ("location", Some("central processing")) => (Meaning::Site, "集中處理地點"),
        _ => return None,
    };
    let prefix = match (determiner.as_deref(), meaning) {
        (None, _) | (Some("a"), Meaning::Announcement | Meaning::Site) => "",
        (Some("the"), Meaning::Announcement | Meaning::Survey) => "該",
        (Some("this"), Meaning::Survey) => "這項",
        (Some("all"), Meaning::Sample) => "所有",
        _ => return None,
    };
    Some((meaning, format!("{prefix}{noun}")))
}
