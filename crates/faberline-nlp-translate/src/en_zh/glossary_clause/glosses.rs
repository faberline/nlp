//! Reviewed English senses for the Taiwan Traditional Chinese rule path.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

const DATA: &str = include_str!("../../../data/en_zh_gloss_v1.tsv");
const CLASSES: &[&str] = &[
    "abstract", "event", "format", "human", "info", "medium", "org", "place", "supply", "text",
    "thing", "time", "unit",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Pos {
    Noun,
    Verb,
    Adjective,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Gloss {
    pub(super) lemma: &'static str,
    pub(super) pos: Pos,
    pub(super) sense: &'static str,
    pub(super) forms: &'static str,
    pub(super) class: &'static str,
    pub(super) subjects: &'static str,
    pub(super) objects: &'static str,
    pub(super) chinese: &'static str,
}

impl Gloss {
    fn read(row: &'static str) -> Option<Self> {
        let columns: Vec<_> = row.split('\t').collect();
        let [
            lemma,
            pos,
            sense,
            forms,
            class,
            subjects,
            objects,
            chinese,
            evidence,
        ] = columns[..]
        else {
            return None;
        };
        let pos = match pos {
            "noun" => Pos::Noun,
            "verb" => Pos::Verb,
            "adj" => Pos::Adjective,
            _ => return None,
        };
        if !spelling(lemma)
            || (forms != "-" && !forms.split('|').all(spelling))
            || sense.is_empty()
            || chinese.is_empty()
            || !evidence.split('|').all(valid_id)
            || match pos {
                Pos::Noun => !CLASSES.contains(&class),
                Pos::Verb => class != "-" || subjects == "-",
                Pos::Adjective => class != "-" || subjects != "-" || objects == "-",
            }
        {
            return None;
        }
        Some(Self {
            lemma,
            pos,
            sense,
            forms,
            class,
            subjects,
            objects,
            chinese,
        })
    }
}

fn spelling(value: &str) -> bool {
    !value.is_empty()
        && value.trim() == value
        && !value.contains("  ")
        && value
            .bytes()
            .all(|ch| ch.is_ascii_lowercase() || matches!(ch, b' ' | b'-' | b'\''))
}

fn valid_id(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == b'-')
}

struct Table {
    index: BTreeMap<&'static str, Vec<Gloss>>,
}

impl Table {
    fn read(data: &'static str) -> Option<Self> {
        let rows = data
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty());
        let entries: Vec<_> = rows.map(Gloss::read).collect::<Option<_>>()?;
        let lemmas: BTreeSet<_> = entries.iter().map(|row| (row.lemma, row.pos)).collect();
        let roles_ok = |roles: &str| {
            roles == "-"
                || roles.split(',').all(|item| {
                    CLASSES.contains(&item)
                        || item
                            .strip_prefix('@')
                            .is_some_and(|lemma| lemmas.contains(&(lemma, Pos::Noun)))
                })
        };
        let verbs_ok = |verbs: &str| {
            verbs == "-"
                || verbs
                    .split(',')
                    .all(|verb| lemmas.contains(&(verb, Pos::Verb)))
        };
        let mut keys = BTreeSet::new();
        let mut index: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for entry in entries {
            if !keys.insert((entry.lemma, entry.pos, entry.sense))
                || match entry.pos {
                    Pos::Noun => !verbs_ok(entry.subjects) || !verbs_ok(entry.objects),
                    _ => !roles_ok(entry.subjects) || !roles_ok(entry.objects),
                }
            {
                return None;
            }
            let mut forms = BTreeSet::from([entry.lemma]);
            if entry.forms != "-" {
                forms.extend(entry.forms.split('|'));
            }
            for form in forms {
                index.entry(form).or_default().push(entry);
            }
        }
        Some(Self { index })
    }
}

static TABLE: LazyLock<Option<Table>> = LazyLock::new(|| Table::read(DATA));

pub(super) fn lookup(surface: &str, pos: Pos) -> impl Iterator<Item = Gloss> + '_ {
    TABLE
        .as_ref()
        .and_then(|table| table.index.get(surface))
        .into_iter()
        .flatten()
        .copied()
        .filter(move |entry| entry.pos == pos)
}

#[cfg(test)]
mod tests {
    use super::{DATA, Pos, TABLE, lookup};

    #[test]
    fn the_reviewed_table_is_valid_and_senses_keep_their_roles() {
        assert!(TABLE.is_some());
        assert_eq!(
            DATA.lines()
                .filter(|line| !line.starts_with('#') && !line.is_empty())
                .count(),
            198
        );
        let senses: Vec<_> = lookup("collects", Pos::Verb).collect();
        assert_eq!(senses.len(), 2);
        assert!(
            senses
                .iter()
                .any(|sense| sense.objects == "info" && sense.chinese == "蒐集")
        );
        assert!(
            senses
                .iter()
                .any(|sense| sense.objects == "@sample,@water sample" && sense.chinese == "採集")
        );
    }
}
