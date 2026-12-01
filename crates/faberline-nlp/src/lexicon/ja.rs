//! Japanese (`ja`) Viterbi minimum-cost segmentation, inflectional stem+tail matching
//! via `ja_inflect.tsv`, and UD-aligned morpheme splitting.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::format::{LangGroup, NONE_U32};
use super::{
    JaInflectRule, SemanticClass, code_to_upos, db, decided_from_mask, lookup_ja,
    mask_to_candidates,
};
use crate::Span;
use crate::doc::Upos;

const MAX_WORD_CHARS: usize = 16;
const MAX_STEM_CHARS: usize = 8;
const SINGLE_OOV_COST: u32 = 1800;
const KATAKANA_OOV_BASE_COST: u32 = 900;
const KATAKANA_OOV_PER_CHAR_COST: u32 = 80;

/// One segmented Japanese token (with conjugated verbs/adjectives already split into
/// UD-aligned morpheme tokens such as `買っ` + `た`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JaSegment {
    pub span: Span,
    pub decided_upos: Option<Upos>,
    pub upos_mask: u32,
    pub upos_candidates: Vec<Upos>,
    pub lemma: Option<String>,
    pub sem_class: Option<SemanticClass>,
}

#[derive(Clone)]
struct InflectEntry {
    rule: JaInflectRule,
    paradigm: &'static str,
    dict_ending: &'static str,
    tail_chars: usize,
}

struct JaInflectIndex {
    by_first_char: HashMap<char, Vec<InflectEntry>>,
}

fn paradigm_dict_ending(paradigm: &str) -> Option<&'static str> {
    match paradigm {
        "godan_ka" | "godan_iku" => Some("く"),
        "godan_ga" => Some("ぐ"),
        "godan_sa" => Some("す"),
        "godan_ta" => Some("つ"),
        "godan_na" => Some("ぬ"),
        "godan_ba" => Some("ぶ"),
        "godan_ma" => Some("む"),
        "godan_ra" => Some("る"),
        "godan_wa" => Some("う"),
        "ichidan" => Some("る"),
        "adj_i" => Some("い"),
        "sahen" => Some("する"),
        "kahen" => Some("来る"),
        _ => None,
    }
}

fn inflect_index() -> &'static JaInflectIndex {
    static IDX: OnceLock<JaInflectIndex> = OnceLock::new();
    IDX.get_or_init(|| {
        let db = db();
        let mut by_first_char: HashMap<char, Vec<InflectEntry>> = HashMap::new();
        for rule in db.ja_inflect_rules() {
            let Some(paradigm) = db.infl_str(rule.infl_id) else {
                continue;
            };
            let Some(dict_ending) = paradigm_dict_ending(paradigm) else {
                continue;
            };
            let Some(first_ch) = rule.conjugated_tail.chars().next() else {
                continue;
            };
            let tail_chars = rule.conjugated_tail.chars().count();
            by_first_char
                .entry(first_ch)
                .or_default()
                .push(InflectEntry {
                    rule,
                    paradigm,
                    dict_ending,
                    tail_chars,
                });
        }
        // Sort longest tail first for clean matching.
        for list in by_first_char.values_mut() {
            list.sort_by_key(|b| std::cmp::Reverse(b.tail_chars));
        }
        JaInflectIndex { by_first_char }
    })
}

#[inline]
fn is_katakana_run_char(c: char) -> bool {
    matches!(c, '\u{30A1}'..='\u{30FA}' | '\u{30FC}' | '\u{30FD}'..='\u{30FE}')
}

#[inline]
fn is_ascii_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

#[inline]
fn is_ja_stem_char(c: char) -> bool {
    matches!(
        c,
        '\u{4E00}'..='\u{9FFF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{3041}'..='\u{309F}'
            | '\u{30A1}'..='\u{30FF}'
            | '々'
            | '〆'
    )
}

#[derive(Clone)]
enum EdgeKind {
    Lexicon,
    HagakiTopic(String),
    MealSaury,
    Oov,
    Inflected {
        dict_lemma: String,
        sem_class: Option<SemanticClass>,
        split_morphemes: &'static str,
        stem_chars: usize,
    },
}

#[derive(Clone)]
struct BackEdge {
    len_chars: usize,
    kind: EdgeKind,
}

fn overlaps_custom_term(
    start: usize,
    end: usize,
    text: &str,
    byte_offs: &[usize],
    custom_terms: &[(&str, usize)],
) -> bool {
    custom_terms.iter().any(|(term, len)| {
        (start.saturating_sub(len.saturating_sub(1))..end)
            .any(|at| at + len < byte_offs.len() && text[byte_offs[at]..].starts_with(term))
    })
}

// にさん can win the lattice before a hiragana fish name. Repair that
// boundary only for a meal's に and a distinct object of a cooking verb.
fn resolve_meal_saury(
    path: &mut Vec<(usize, usize, BackEdge)>,
    text: &str,
    byte_offs: &[usize],
    custom_terms: &[(&str, usize)],
) {
    for first in (1..path.len()).rev() {
        let start = path[first].0;
        let end = start + 4;
        if !text[byte_offs[start]..].starts_with("にさんまを") {
            continue;
        }
        let meal = ["朝食", "昼食", "夕食", "朝ご飯", "昼ご飯", "晩ご飯"]
            .into_iter()
            .find_map(|meal| {
                let begin = byte_offs[start].checked_sub(meal.len())?;
                if text.get(begin..byte_offs[start]) != Some(meal) {
                    return None;
                }
                (first.saturating_sub(3)..first).find(|&i| byte_offs[path[i].0] == begin)
            });
        let Some(meal) = meal else { continue };
        if meal > 0 && &text[byte_offs[path[meal - 1].0]..byte_offs[path[meal].0]] == "の"
            || overlaps_custom_term(path[meal].0, end + 1, text, byte_offs, custom_terms)
        {
            continue;
        }
        let Some(object_case) = (first..path.len()).find(|&i| path[i].0 >= end) else {
            continue;
        };
        if path[object_case].0 != end || path[object_case].1 != end + 1 {
            continue;
        }
        let Some((verb_begin, verb_end, verb)) = path.get(object_case + 1) else {
            continue;
        };
        let verb = match &verb.kind {
            EdgeKind::Inflected { dict_lemma, .. } => dict_lemma,
            EdgeKind::Lexicon => &text[byte_offs[*verb_begin]..byte_offs[*verb_end]],
            _ => continue,
        };
        if matches!(verb, "焼く" | "食べる" | "煮る") {
            path.splice(
                first..object_case,
                [(
                    start,
                    end,
                    BackEdge {
                        len_chars: end - start,
                        kind: EdgeKind::MealSaury,
                    },
                )],
            );
        }
    }
}

fn has_human_topic(surface: &str) -> bool {
    const PERSONAL_PRONOUNS: &[&str] = &[
        "私",
        "わたし",
        "あたし",
        "僕",
        "ぼく",
        "俺",
        "おれ",
        "彼",
        "彼女",
        "君",
        "きみ",
        "あなた",
        "お前",
        "私たち",
        "僕たち",
        "彼ら",
        "彼女たち",
    ];
    // These kinship and social roles denote people even without a semantic tag.
    const HUMAN_NOUNS: &[&str] = &[
        "父",
        "母",
        "父親",
        "母親",
        "兄",
        "姉",
        "弟",
        "妹",
        "息子",
        "娘",
        "子供",
        "子ども",
        "祖父",
        "祖母",
        "孫",
        "伯父",
        "伯母",
        "叔父",
        "叔母",
        "甥",
        "姪",
        "夫",
        "妻",
        "友達",
        "学生",
        "生徒",
        "児童",
        "教師",
        "先生",
        "男",
        "女",
        "男性",
        "女性",
        "大人",
        "医師",
        "医者",
        "社員",
        "記者",
        "選手",
    ];
    let role_head = surface.strip_suffix('長');
    let is_leadership_role = matches!(
        role_head,
        Some("店" | "社" | "部" | "課" | "校" | "学" | "院" | "局" | "会" | "隊" | "班" | "船")
    );
    lookup_ja(surface).is_some_and(|hit| {
        hit.sem_class == Some(SemanticClass::Person)
            || (hit.upos_candidates.contains(&Upos::Pron) && PERSONAL_PRONOUNS.contains(&surface))
            || (hit.decided_upos == Some(Upos::Noun)
                && (HUMAN_NOUNS.contains(&surface) || is_leadership_role))
    })
}

fn strip_hagaki_copula(text: &str) -> Option<&str> {
    if let Some(negative) = text
        .strip_prefix("では")
        .or_else(|| text.strip_prefix("じゃ"))
    {
        // The contracted and uncontracted forms take the same finite endings.
        return [
            "ありませんでした",
            "なかったです",
            "ありません",
            "ないです",
            "なかった",
            "ない",
        ]
        .into_iter()
        .find_map(|ending| negative.strip_prefix(ending));
    }
    ["だった", "でした", "です", "だ"]
        .into_iter()
        .find_map(|form| text.strip_prefix(form))
}

fn follows_with_age_or_copula(suffix: &str) -> bool {
    let phrase = suffix
        .split(['。', '、', '！', '？', '!', '?', ',', '」', '』'])
        .next()
        .unwrap_or(suffix);
    if let Some(tail) = phrase.strip_prefix('の') {
        return ["頃", "ころ", "時", "とき"]
            .into_iter()
            .filter_map(|time| tail.strip_prefix(time))
            .any(|rest| {
                rest.is_empty()
                    || rest.starts_with(['に', 'は'])
                    || ["から", "まで", "より"]
                        .into_iter()
                        .any(|case| rest.starts_with(case))
            });
    }
    let Some(tail) = strip_hagaki_copula(phrase) else {
        return false;
    };
    if matches!(tail, "" | "よね" | "かな" | "か" | "よ" | "ね" | "な") {
        return true;
    }
    // Quoted predicates end before と; require an actual reporting expression.
    tail.strip_prefix('と').is_some_and(|report| {
        [
            "言", "話", "語", "述べ", "答え", "伝え", "説明", "報告", "書", "聞", "思",
        ]
        .into_iter()
        .any(|stem| report.starts_with(stem))
    })
}

fn next_hagaki_clause<'a>(suffix: &'a str, following_text: &'a str) -> Option<&'a str> {
    let tail = strip_hagaki_copula(suffix)?;
    let context = if tail.is_empty() {
        following_text.strip_prefix('。')?
    } else {
        let contrast = ["が", "けれども", "けれど", "けど"]
            .into_iter()
            .find_map(|link| tail.strip_prefix(link))?;
        if contrast.is_empty() {
            following_text
        } else {
            contrast
        }
    };
    let inline_space = [' ', '\t', '\u{3000}'];
    let clause = context.trim_start_matches(inline_space);
    let clause = clause.strip_prefix(['、', '，', ',']).unwrap_or(clause);
    clause
        .trim_start_matches(inline_space)
        .split(['。', '、', '！', '？', '!', '?', ',', '」', '』'])
        .next()
}

fn occupation_stem(stem: &str) -> bool {
    matches!(
        stem,
        "配達" | "郵便" | "駅" | "店" | "乗務" | "職" | "教" | "乗員"
    )
}

fn actor_before_hagaki_time(leading: &str) -> Option<&str> {
    let actor = leading.strip_suffix(['も', 'は', 'が'])?;
    let noun = ["この", "その", "あの"]
        .into_iter()
        .find_map(|modifier| actor.strip_prefix(modifier))
        .unwrap_or(actor);
    (has_human_topic(noun)
        || noun.strip_suffix('員').is_some_and(occupation_stem)
        || noun == "同僚")
        .then_some(actor)
}

fn same_actor_hagaki_predicate<'a>(clause: &'a str, actor: &str) -> &'a str {
    clause
        .strip_prefix(actor)
        .and_then(|tail| tail.strip_prefix(['も', 'は', 'が']))
        .unwrap_or(clause)
}

fn hagaki_age_predicate(clause: &str, age_nouns: &[&str], copulas: &[&str]) -> bool {
    let Some(predicate) = copulas
        .iter()
        .copied()
        .find_map(|form| clause.strip_suffix(form))
    else {
        return false;
    };
    let adjective = |word| lookup_ja(word).is_some_and(|hit| hit.decided_upos == Some(Upos::Adj));
    age_nouns
        .iter()
        .copied()
        .filter_map(|noun| predicate.strip_suffix(noun))
        .any(|modifier| {
            if modifier.is_empty() || adjective(modifier) {
                return true;
            }
            if let Some(stem) = modifier.strip_suffix('な') {
                return adjective(stem);
            }
            // A short bound Kanji stem can form an adjective compound, e.g. 礼儀正しい.
            let mut chars = modifier.char_indices().peekable();
            for _ in 0..2 {
                if !chars
                    .next()
                    .is_some_and(|(_, ch)| matches!(ch, '\u{4e00}'..='\u{9fff}'))
                {
                    break;
                }
                if chars
                    .peek()
                    .is_some_and(|(at, _)| adjective(&modifier[*at..]))
                {
                    return true;
                }
            }
            false
        })
}

fn contrasts_with_current_person(
    leading: &str,
    time: &str,
    suffix: &str,
    following_text: &str,
) -> bool {
    if !matches!(time, "昔" | "以前" | "かつて" | "当時") {
        return false;
    }
    let actor = actor_before_hagaki_time(leading);
    if !leading.is_empty() && actor.is_none() {
        return false;
    }
    let Some(clause) = next_hagaki_clause(suffix, following_text) else {
        return false;
    };
    if let Some(current) = ["今は", "いまは", "現在は"]
        .into_iter()
        .find_map(|topic| clause.strip_prefix(topic))
    {
        let current = current.trim_start_matches([' ', '\t', '\u{3000}']);
        return match actor {
            Some(actor) => hagaki_age_predicate(
                same_actor_hagaki_predicate(current, actor),
                &["大人", "成人"],
                &["だ", "です"],
            ),
            None => ["だ", "です"]
                .into_iter()
                .filter_map(|form| current.strip_suffix(form))
                .any(has_human_topic),
        };
    }
    (suffix.starts_with("では") || suffix.starts_with("じゃ"))
        && actor.is_some_and(|actor| {
            let child = clause.strip_prefix("昔は").unwrap_or(clause);
            hagaki_age_predicate(
                same_actor_hagaki_predicate(child, actor),
                &["子", "子供", "子ども"],
                &["だった", "でした"],
            )
        })
}

fn has_linked_human_topic(
    left: &str,
    before: &[(usize, usize, BackEdge)],
    text: &str,
    byte_offs: &[usize],
    boundary: usize,
) -> bool {
    let preceding = before
        .last()
        .filter(|(_, end, _)| *end == boundary)
        .map(|(start, end, _)| &text[byte_offs[*start]..byte_offs[*end]]);
    if left == "員" {
        // Only a lexical occupation stem identifies a person; 員 also counts members.
        return preceding.is_some_and(occupation_stem);
    }
    if left == "僚" {
        return preceding == Some("同");
    }
    if left == "人" {
        // 人 also counts people. Require a modifier that identifies a person.
        return matches!(
            preceding,
            Some(
                "の" | "この"
                    | "その"
                    | "あの"
                    | "どの"
                    | "隣"
                    | "近所"
                    | "知"
                    | "友"
                    | "通行"
                    | "旅"
            )
        );
    }
    if let Some(stem) = left.strip_suffix('郎') {
        let stem = if stem.is_empty() {
            preceding.unwrap_or("")
        } else {
            stem
        };
        // A traditional given-name ending can be separated by the lattice.
        return (1..=2).contains(&stem.chars().count())
            && stem.chars().all(|c| matches!(c, '\u{4e00}'..='\u{9fff}'));
    }
    if let Some(stem) = left.strip_suffix('子') {
        let stem = if stem.is_empty() {
            preceding.unwrap_or("")
        } else {
            stem
        };
        let full = format!("{stem}子");
        // Known common nouns keep their existing reading.
        return (1..=2).contains(&stem.chars().count())
            && stem.chars().all(|c| matches!(c, '\u{4e00}'..='\u{9fff}'))
            && lookup_ja(&full).is_none();
    }
    const HONORIFICS: &[&str] = &["さん", "さま", "様", "君", "くん", "ちゃん", "氏"];
    HONORIFICS.iter().any(|honorific| {
        let Some(stem) = left.strip_suffix(*honorific) else {
            return false;
        };
        if !stem.is_empty() {
            return has_human_topic(stem);
        }
        preceding.is_some_and(has_human_topic)
    })
}

fn resolve_hagaki_topic(
    path: &mut Vec<(usize, usize, BackEdge)>,
    text: &str,
    byte_offs: &[usize],
    custom_terms: &[(&str, usize)],
    following_text: &str,
) {
    let mut index = 1;
    while index < path.len() {
        let (subject_start, subject_end, _) = &path[index - 1];
        let (start, end, edge) = &path[index];
        let (start, end) = (*start, *end);
        if end - start != 3
            || !matches!(edge.kind, EdgeKind::Lexicon)
            || &text[byte_offs[start]..byte_offs[end]] != "はがき"
            || *subject_end != start
        {
            index += 1;
            continue;
        }
        let left = &text[byte_offs[*subject_start]..byte_offs[start]];
        let suffix = &text[byte_offs[end]..];
        let explicit_person = has_human_topic(left)
            || has_linked_human_topic(left, &path[..index - 1], text, byte_offs, *subject_start);
        let compound = path
            .get(index + 1)
            .filter(|(next_start, _, next)| {
                explicit_person && *next_start == end && matches!(next.kind, EdgeKind::Lexicon)
            })
            .and_then(|(_, next_end, _)| {
                let reading = format!("ガキ{}", &text[byte_offs[end]..byte_offs[*next_end]]);
                lookup_ja(&reading)
                    .filter(|hit| hit.decided_upos == Some(Upos::Noun))
                    .map(|_| (*next_end, reading))
            });
        let (noun_end, lemma) = if let Some(compound) = compound {
            compound
        } else if (explicit_person && follows_with_age_or_copula(suffix))
            || contrasts_with_current_person(
                &text[..byte_offs[*subject_start]],
                left,
                suffix,
                following_text,
            )
        {
            (end, "ガキ".to_owned())
        } else {
            index += 1;
            continue;
        };
        if !overlaps_custom_term(start, noun_end, text, byte_offs, custom_terms) {
            path[index].1 = noun_end;
            path[index].2 = BackEdge {
                len_chars: noun_end - start,
                kind: EdgeKind::HagakiTopic(lemma),
            };
            if noun_end != end {
                path.remove(index + 1);
            }
        }
        index += 1;
    }
}

fn resolve_noon_endpoint(
    path: &mut [(usize, usize, BackEdge)],
    chars: &[char],
    text: &str,
    byte_offs: &[usize],
    custom_terms: &[(&str, usize)],
    verified_sentence_tail: bool,
) {
    // These forms can continue 昼ま (daytime) with a copula or では even
    // when the lattice selected a separate で. Keep ambiguous readings.
    const DAYTIME_CONTINUATIONS: &[&str] = &[
        "して",
        "しょう",
        "ある",
        "あり",
        "あっ",
        "あろ",
        "ござ",
        "ない",
        "なく",
        "なかっ",
        "なけれ",
    ];
    for index in 1..path.len() {
        let (start, middle, first) = &path[index - 1];
        let (next_start, end, second) = &path[index];
        let (start, middle, next_start, end) = (*start, *middle, *next_start, *end);
        if first.len_chars != 2
            || second.len_chars != 1
            || middle != next_start
            || !matches!(first.kind, EdgeKind::Lexicon)
            || !matches!(second.kind, EdgeKind::Lexicon)
            || chars[start..end] != ['昼', 'ま', 'で']
        {
            continue;
        }
        let in_context = match chars.get(end) {
            Some('。' | '！' | '？' | '!' | '?') => true,
            Some(&ch) => is_ja_stem_char(ch),
            None => verified_sentence_tail,
        };
        let suffix = &text[byte_offs[end]..];
        let followed_by_topic_particle = suffix.starts_with('は')
            && path
                .get(index + 1)
                .is_some_and(|(_, _, edge)| edge.len_chars == 1);
        // Plain した may be the remainder of the daytime copula でした.
        // The selected する inflection with たい is a distinct action.
        let ambiguous_past = suffix.starts_with("した")
            && !path.get(index + 1).is_some_and(|(next, _, edge)| {
                *next == end
                    && matches!(
                        &edge.kind,
                        EdgeKind::Inflected {
                            dict_lemma,
                            split_morphemes,
                            stem_chars: 0,
                            ..
                        } if dict_lemma == "する"
                            && split_morphemes.split('+').any(|piece| piece.ends_with("/たい/AUX"))
                    )
            });
        if !in_context
            || followed_by_topic_particle
            || ambiguous_past
            || DAYTIME_CONTINUATIONS
                .iter()
                .any(|part| suffix.starts_with(part))
            || overlaps_custom_term(start, end, text, byte_offs, custom_terms)
        {
            continue;
        }

        // The dictionary favors 昼ま + で by nine cost points. Move the boundary
        // to emit the existing 昼 and まで entries without changing other costs.
        let boundary = start + 1;
        path[index - 1].1 = boundary;
        path[index - 1].2.len_chars = 1;
        path[index].0 = boundary;
        path[index].2.len_chars = 2;
    }
}

/// Look up the best-cost `zh-Hant` translation gloss (`counterpart`) for a Japanese surface form,
/// preferring entries matching `upos` when provided.
pub fn lookup_ja_gloss(surface: &str, upos: Option<Upos>) -> Option<&'static str> {
    let db = db();
    let entries = db.lookup_raw(LangGroup::Ja, surface);
    if entries.is_empty() {
        return None;
    }
    if let Some(u) = upos {
        let bit = 1u32 << (u as u8);
        if let Some(best) = entries
            .iter()
            .filter(|e| {
                e.extra_off != NONE_U32
                    && ((e.upos_mask & bit) != 0 || code_to_upos(e.decided_upos) == Some(u))
            })
            .min_by_key(|e| e.cost)
            && let Some(gloss) = db.str_at(best.extra_off)
        {
            return Some(gloss);
        }
    }
    entries
        .iter()
        .filter(|e| e.extra_off != NONE_U32)
        .min_by_key(|e| e.cost)
        .and_then(|e| db.str_at(e.extra_off))
}

/// One first-party Taiwan Traditional Chinese sense of a Japanese headword.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JaZhHantSense {
    pub id: &'static str,
    pub gloss: &'static str,
    pub usage: &'static str,
    pub source: &'static str,
}

struct JaSenseGroup {
    lemma: &'static str,
    upos: u8,
    senses: &'static [JaZhHantSense],
}

include!(concat!(env!("OUT_DIR"), "/ja_zh_hant_senses.rs"));

/// Return the senses for an exact dictionary headword and UPOS.
///
/// The result is sorted by sense ID. An unknown key has no senses. This
/// lookup does not select a sense or change the default from `lookup_ja_gloss`.
pub fn lookup_ja_zh_hant_senses(lemma: &str, upos: Upos) -> &'static [JaZhHantSense] {
    let key = (lemma, upos as u8);
    JA_ZH_HANT_SENSES
        .binary_search_by(|group| (group.lemma, group.upos).cmp(&key))
        .map_or(&[], |index| JA_ZH_HANT_SENSES[index].senses)
}

#[cfg(test)]
mod sense_lookup_tests {
    use super::{Upos, lookup_ja_gloss, lookup_ja_zh_hant_senses};

    #[test]
    fn lookup_returns_distinct_senses_only_for_an_exact_key() {
        let senses = lookup_ja_zh_hant_senses("通す", Upos::Verb);
        for id in ["guide-through", "admit", "sustain"] {
            assert!(senses.iter().any(|sense| sense.id == id), "{id}");
        }
        assert!(senses.windows(2).all(|pair| pair[0].id < pair[1].id));
        assert!(lookup_ja_zh_hant_senses("通す", Upos::Noun).is_empty());
        assert!(lookup_ja_zh_hant_senses("通した", Upos::Verb).is_empty());
    }

    #[test]
    fn lookup_keeps_written_readings_and_derived_headwords_separate() {
        let ids = |lemma| {
            lookup_ja_zh_hant_senses(lemma, Upos::Verb)
                .iter()
                .map(|sense| sense.id)
                .collect::<Vec<_>>()
        };
        assert!(ids("取れる").contains(&"detach"));
        assert!(ids("取れる").contains(&"obtain"));
        assert!(!ids("取れる").contains(&"ability"));
        assert!(ids("撮れる").contains(&"ability"));
        assert!(ids("試験する").contains(&"test-property"));
    }

    #[test]
    fn lookup_exposes_noun_senses_and_preserves_the_single_default() {
        for (headword, default, senses) in [
            (
                "ソフト",
                "軟體",
                &[
                    ("soft-serve", "霜淇淋"),
                    ("softball", "壘球"),
                    ("software", "軟體"),
                ][..],
            ),
            (
                "アルバム",
                "相簿",
                &[("music-album", "音樂專輯"), ("photo-album", "相簿")][..],
            ),
            (
                "ポスト",
                "郵筒",
                &[
                    ("goalpost", "球門柱"),
                    ("home-mailbox", "信箱"),
                    ("mailbox", "郵筒"),
                    ("position", "職位"),
                    ("social-post", "貼文"),
                ][..],
            ),
        ] {
            assert_eq!(lookup_ja_gloss(headword, Some(Upos::Noun)), Some(default));
            assert!(lookup_ja_zh_hant_senses(headword, Upos::Verb).is_empty());
            assert!(
                lookup_ja_zh_hant_senses(headword, Upos::Noun)
                    .iter()
                    .map(|sense| (sense.id, sense.gloss))
                    .eq(senses.iter().copied()),
                "{headword}"
            );
        }
    }
}

/// Segment a Japanese character slice using Viterbi minimum-cost DP over `ja.tsv`
/// and `ja_inflect.tsv`, emitting UD-aligned tokens (splitting conjugated verbs/adjectives
/// into stem + auxiliary morphemes).
pub fn segment_ja(chars: &[char], base_char: usize) -> Vec<JaSegment> {
    segment_ja_with_lexicon(chars, base_char, &[])
}

/// Segment a Japanese character slice with caller-supplied custom lexicon terms honored at low cost.
pub fn segment_ja_with_lexicon(
    chars: &[char],
    base_char: usize,
    extra_lexicon: &[String],
) -> Vec<JaSegment> {
    segment_ja_with_context(chars, base_char, extra_lexicon, false, "")
}

fn lexicon_segment(span: Span, surface: &str) -> JaSegment {
    if let Some(hit) = lookup_ja(surface) {
        JaSegment {
            span,
            decided_upos: hit.decided_upos,
            upos_mask: hit.upos_mask,
            upos_candidates: hit.upos_candidates,
            lemma: hit.lemma,
            sem_class: hit.sem_class,
        }
    } else {
        JaSegment {
            span,
            decided_upos: None,
            upos_mask: 0,
            upos_candidates: Vec::new(),
            lemma: None,
            sem_class: None,
        }
    }
}

fn hagaki_topic_segments(start: usize, end: usize, lemma: &str) -> [JaSegment; 2] {
    let boundary = start + 1;
    let mut noun = lexicon_segment(
        Span {
            start_char: boundary,
            end_char: end,
        },
        lemma,
    );
    noun.lemma.get_or_insert_with(|| lemma.to_owned());
    [
        lexicon_segment(
            Span {
                start_char: start,
                end_char: boundary,
            },
            "は",
        ),
        noun,
    ]
}

pub(crate) fn segment_ja_with_context(
    chars: &[char],
    base_char: usize,
    extra_lexicon: &[String],
    verified_sentence_tail: bool,
    following_text: &str,
) -> Vec<JaSegment> {
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }

    let custom_terms: Vec<(&str, usize)> = extra_lexicon
        .iter()
        .filter(|t| !t.is_empty() && !t.chars().any(char::is_whitespace))
        .map(|t| (t.as_str(), t.chars().count()))
        .collect();

    let mut text = String::with_capacity(n * 3);
    let mut byte_offs = Vec::with_capacity(n + 1);
    for &c in chars {
        byte_offs.push(text.len());
        text.push(c);
    }
    byte_offs.push(text.len());

    let db = db();
    let infl_idx = inflect_index();

    let mut dp_cost = vec![u32::MAX; n + 1];
    let mut back: Vec<Option<BackEdge>> = vec![None; n + 1];
    dp_cost[0] = 0;

    let mut i = 0usize;
    while i < n {
        if dp_cost[i] == u32::MAX {
            i += 1;
            continue;
        }
        let base_cost = dp_cost[i];
        let ch = chars[i];

        if ch.is_whitespace() {
            if base_cost < dp_cost[i + 1] {
                dp_cost[i + 1] = base_cost;
                back[i + 1] = Some(BackEdge {
                    len_chars: 1,
                    kind: EdgeKind::Oov,
                });
            }
            i += 1;
            continue;
        }

        // Contiguous ASCII alphanumeric run.
        if is_ascii_word_char(ch) {
            let mut j = i + 1;
            while j < n && is_ascii_word_char(chars[j]) {
                j += 1;
            }
            let cand_cost = base_cost + 200;
            if cand_cost < dp_cost[j] {
                dp_cost[j] = cand_cost;
                back[j] = Some(BackEdge {
                    len_chars: j - i,
                    kind: EdgeKind::Oov,
                });
            }
            i = j;
            continue;
        }

        // Single-char OOV fallback.
        let oov_cost = base_cost + SINGLE_OOV_COST;
        if oov_cost < dp_cost[i + 1] {
            dp_cost[i + 1] = oov_cost;
            back[i + 1] = Some(BackEdge {
                len_chars: 1,
                kind: EdgeKind::Oov,
            });
        }

        // Contiguous Katakana OOV run so loanwords don't shatter into single chars.
        if is_katakana_run_char(ch) {
            let mut j = i + 1;
            while j < n && is_katakana_run_char(chars[j]) {
                j += 1;
            }
            if j - i >= 2 {
                let kat_cost = base_cost
                    + KATAKANA_OOV_BASE_COST
                    + ((j - i) as u32) * KATAKANA_OOV_PER_CHAR_COST;
                if kat_cost < dp_cost[j] {
                    dp_cost[j] = kat_cost;
                    back[j] = Some(BackEdge {
                        len_chars: j - i,
                        kind: EdgeKind::Oov,
                    });
                }
            }
        }

        // Exact lexicon common-prefix matches.
        let rest = &text[byte_offs[i]..];
        for &(term, term_chars) in &custom_terms {
            if i + term_chars <= n && rest.starts_with(term) {
                let end = i + term_chars;
                let cand_cost = base_cost + 250;
                if cand_cost < dp_cost[end] {
                    dp_cost[end] = cand_cost;
                    back[end] = Some(BackEdge {
                        len_chars: term_chars,
                        kind: EdgeKind::Lexicon,
                    });
                }
            }
        }
        let max_c = MAX_WORD_CHARS.min(n - i);
        db.common_prefix_search(
            LangGroup::Ja,
            rest,
            max_c,
            |_byte_len, char_len, entries| {
                let min_cost = entries.iter().map(|e| e.cost as u32).min().unwrap_or(1500);
                let end = i + char_len;
                let cand_cost = base_cost + min_cost;
                if cand_cost < dp_cost[end] {
                    dp_cost[end] = cand_cost;
                    back[end] = Some(BackEdge {
                        len_chars: char_len,
                        kind: EdgeKind::Lexicon,
                    });
                }
            },
        );

        // Inflected verb/adjective lattice edges via ja_inflect.tsv.
        if is_ja_stem_char(ch) {
            let max_stem = MAX_STEM_CHARS.min(n - i);
            for stem_len in 0..=max_stem {
                let stem_end = i + stem_len;
                if stem_end >= n {
                    break;
                }
                if stem_len > 0 && !is_ja_stem_char(chars[stem_end - 1]) {
                    break;
                }
                let tail_ch = chars[stem_end];
                let Some(candidates) = infl_idx.by_first_char.get(&tail_ch) else {
                    continue;
                };
                let tail_rest = &text[byte_offs[stem_end]..];
                let stem_str = &text[byte_offs[i]..byte_offs[stem_end]];

                for inf in candidates {
                    if !tail_rest.starts_with(inf.rule.conjugated_tail) {
                        continue;
                    }
                    // Check stem_drop_chars compatibility: 0-char stem only for 2-char drop (sahen/kahen).
                    if stem_len == 0 && inf.rule.stem_drop_chars < 2 {
                        continue;
                    }

                    let dict_form = if stem_len == 0 {
                        inf.dict_ending.to_owned()
                    } else {
                        format!("{stem_str}{}", inf.dict_ending)
                    };

                    // Also handle くる for kahen when hiragana (standalone or compound).
                    let hit = lookup_ja(&dict_form).or_else(|| {
                        if inf.paradigm == "kahen" {
                            if stem_len == 0 {
                                lookup_ja("くる")
                            } else {
                                lookup_ja(&format!("{stem_str}くる"))
                            }
                        } else {
                            None
                        }
                    });
                    let Some(entry) = hit else {
                        continue;
                    };
                    if entry.infl != Some(inf.paradigm) {
                        continue;
                    }

                    let end = stem_end + inf.tail_chars;
                    let cand_cost = base_cost + (entry.cost as u32) + (inf.rule.cost_delta as u32);
                    if cand_cost < dp_cost[end] {
                        dp_cost[end] = cand_cost;
                        back[end] = Some(BackEdge {
                            len_chars: end - i,
                            kind: EdgeKind::Inflected {
                                dict_lemma: entry.lemma.unwrap_or(dict_form),
                                sem_class: entry.sem_class,
                                split_morphemes: inf.rule.split_morphemes,
                                stem_chars: stem_len,
                            },
                        });
                    }
                }
            }
        }

        i += 1;
    }

    // Reconstruct path in forward order.
    let mut path: Vec<(usize, usize, BackEdge)> = Vec::new();
    let mut pos = n;
    while pos > 0 {
        let edge = back[pos].clone().unwrap_or(BackEdge {
            len_chars: 1,
            kind: EdgeKind::Oov,
        });
        let start = pos - edge.len_chars;
        path.push((start, pos, edge));
        pos = start;
    }
    path.reverse();
    if text.contains("はがき") {
        resolve_hagaki_topic(&mut path, &text, &byte_offs, &custom_terms, following_text);
    }
    resolve_noon_endpoint(
        &mut path,
        chars,
        &text,
        &byte_offs,
        &custom_terms,
        verified_sentence_tail,
    );

    // Recover a dictionary-backed godan passive stem when the lattice instead
    // selects a noun followed by an unrelated ichidan polite negative verb.
    // The canonical bare passive and polite-negative patterns both must exist.
    let mut i = 0;
    while i + 1 < path.len() {
        let (start, middle, first) = &path[i];
        let (next, end, second) = &path[i + 1];
        let (start, middle, next, end) = (*start, *middle, *next, *end);
        let suffix = &text[byte_offs[next]..byte_offs[end]];
        let terminal = matches!(chars.get(end), Some('。' | '？' | '?' | '！' | '!'))
            || (end == n && verified_sentence_tail);
        if middle == next
            && terminal
            && matches!(first.kind, EdgeKind::Lexicon)
            && matches!(&second.kind, EdgeKind::Inflected {
                dict_lemma, stem_chars: 2,
                split_morphemes: "*/<LEMMA>/VERB+ませ/ます/AUX+ん/ん/AUX", ..
            } if dict_lemma == "われる")
            && suffix == "われません"
            && !overlaps_custom_term(start, end, &text, &byte_offs, &custom_terms)
        {
            let stem = &text[byte_offs[start]..byte_offs[middle]];
            if !lookup_ja(stem).is_some_and(|entry| entry.upos_candidates.contains(&Upos::Noun)) {
                i += 1;
                continue;
            }
            let lemma = format!("{stem}う");
            let bare = infl_idx.by_first_char.get(&'わ').is_some_and(|rules| {
                rules.iter().any(|inf| {
                    inf.paradigm == "godan_wa"
                        && inf.rule.conjugated_tail == "われ"
                        && inf.rule.split_morphemes == "*わ/<LEMMA>/VERB+れ/れる/AUX"
                })
            });
            let polite = infl_idx.by_first_char.get(&'い').is_some_and(|rules| {
                rules.iter().any(|inf| {
                    inf.paradigm == "godan_wa"
                        && inf.rule.conjugated_tail == "いません"
                        && inf.rule.split_morphemes == "*い/<LEMMA>/VERB+ませ/ます/AUX+ん/ん/AUX"
                })
            });
            if let Some(entry) = lookup_ja(&lemma)
                .filter(|e| e.infl == Some("godan_wa") && e.upos_candidates.contains(&Upos::Verb))
                .filter(|_| bare && polite)
            {
                let edge = BackEdge {
                    len_chars: end - start,
                    kind: EdgeKind::Inflected {
                        dict_lemma: entry.lemma.unwrap_or(lemma),
                        sem_class: entry.sem_class,
                        split_morphemes: "*わ/<LEMMA>/VERB+れ/れる/AUX+ませ/ます/AUX+ん/ん/AUX",
                        stem_chars: middle - start,
                    },
                };
                path.splice(i..i + 2, [(start, end, edge)]);
            }
        }
        i += 1;
    }

    // Only resolve the selected ambiguous lexical-stem + polite auxiliary
    // path when an existing dictionary-backed finite inflection describes
    // the same two source spans. Do not alter lattice costs.
    let mut index = 0;
    while index + 1 < path.len() {
        let (start, middle, first) = &path[index];
        let (aux_start, end, second) = &path[index + 1];
        let (start, middle, aux_start, end) = (*start, *middle, *aux_start, *end);
        let terminal = match chars.get(end) {
            None => verified_sentence_tail,
            Some('。' | '？' | '?' | '！' | '!') => true,
            Some('か') => match chars.get(end + 1) {
                None => verified_sentence_tail,
                Some('。' | '？' | '?') => true,
                _ => false,
            },
            _ => false,
        };
        if middle != aux_start
            || !terminal
            || !matches!(first.kind, EdgeKind::Lexicon)
            || !matches!(second.kind, EdgeKind::Lexicon)
            || &text[byte_offs[middle]..byte_offs[end]] != "ます"
        {
            index += 1;
            continue;
        }
        if overlaps_custom_term(start, end, &text, &byte_offs, &custom_terms) {
            index += 1;
            continue;
        }
        let stem = &text[byte_offs[start]..byte_offs[middle]];
        let Some(stem_hit) = lookup_ja(stem) else {
            index += 1;
            continue;
        };
        if !stem_hit.upos_candidates.contains(&Upos::Noun)
            || !stem_hit.upos_candidates.contains(&Upos::Adv)
            || stem_hit.upos_candidates.contains(&Upos::Verb)
            || !lookup_ja("ます").is_some_and(|hit| hit.decided_upos == Some(Upos::Aux))
        {
            index += 1;
            continue;
        }
        let replacement = infl_idx.by_first_char.get(&'ま').and_then(|rules| {
            let mut found = None;
            for inf in rules {
                if inf.rule.conjugated_tail != "ます"
                    || inf.rule.split_morphemes != "*/<LEMMA>/VERB+ます/ます/AUX"
                    || inf.tail_chars != end - middle
                    || inf.paradigm != "ichidan"
                    || inf.rule.stem_drop_chars != 1
                    || code_to_upos(inf.rule.head_upos) != Some(Upos::Verb)
                {
                    continue;
                }
                let dict_form = format!("{stem}{}", inf.dict_ending);
                let Some(entry) = lookup_ja(&dict_form) else {
                    continue;
                };
                if entry.infl != Some(inf.paradigm) || !entry.upos_candidates.contains(&Upos::Verb)
                {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(BackEdge {
                    len_chars: end - start,
                    kind: EdgeKind::Inflected {
                        dict_lemma: entry.lemma.unwrap_or(dict_form),
                        sem_class: entry.sem_class,
                        split_morphemes: inf.rule.split_morphemes,
                        stem_chars: middle - start,
                    },
                });
            }
            found
        });
        if let Some(edge) = replacement {
            path.splice(index..index + 2, [(start, end, edge)]);
        }
        index += 1;
    }

    if text.contains("にさんまを") {
        resolve_meal_saury(&mut path, &text, &byte_offs, &custom_terms);
    }
    let mut out = Vec::with_capacity(path.len());
    for (start, end, edge) in path {
        if chars[start..end].iter().all(|c| c.is_whitespace()) {
            continue;
        }
        match edge.kind {
            EdgeKind::Lexicon => {
                out.push(lexicon_segment(
                    Span {
                        start_char: base_char + start,
                        end_char: base_char + end,
                    },
                    &text[byte_offs[start]..byte_offs[end]],
                ));
            }
            EdgeKind::HagakiTopic(lemma) => {
                out.extend(hagaki_topic_segments(
                    base_char + start,
                    base_char + end,
                    &lemma,
                ));
            }
            EdgeKind::MealSaury => {
                let boundary = base_char + start + 1;
                out.push(lexicon_segment(
                    Span {
                        start_char: base_char + start,
                        end_char: boundary,
                    },
                    "に",
                ));
                let mut noun = lexicon_segment(
                    Span {
                        start_char: boundary,
                        end_char: base_char + end,
                    },
                    "サンマ",
                );
                noun.lemma.get_or_insert_with(|| "サンマ".to_owned());
                out.push(noun);
            }
            EdgeKind::Oov => {
                out.push(JaSegment {
                    span: Span {
                        start_char: base_char + start,
                        end_char: base_char + end,
                    },
                    decided_upos: None,
                    upos_mask: 0,
                    upos_candidates: Vec::new(),
                    lemma: None,
                    sem_class: None,
                });
            }
            EdgeKind::Inflected {
                dict_lemma,
                sem_class,
                split_morphemes,
                stem_chars,
            } => {
                let mut cur = start;
                let mut pieces_ok = true;
                let mut split_out = Vec::new();
                for (p_idx, piece) in split_morphemes.split('+').enumerate() {
                    let parts: Vec<&str> = piece.split('/').collect();
                    if parts.len() != 3 {
                        pieces_ok = false;
                        break;
                    }
                    let surf_pat = parts[0];
                    let lemma_pat = parts[1];
                    let upos_str = parts[2];
                    let piece_chars = if let Some(rest) = surf_pat.strip_prefix('*') {
                        stem_chars + rest.chars().count()
                    } else {
                        surf_pat.chars().count()
                    };
                    if piece_chars == 0 || cur + piece_chars > end {
                        pieces_ok = false;
                        break;
                    }
                    let piece_lemma = if lemma_pat == "<LEMMA>" {
                        dict_lemma.clone()
                    } else {
                        lemma_pat.to_owned()
                    };
                    let piece_upos =
                        super::format::upos_str_to_code(upos_str).and_then(code_to_upos);
                    let mask = piece_upos.map(|u| 1u32 << (u as u8)).unwrap_or(0);
                    let piece_surf: String = chars[cur..cur + piece_chars].iter().collect();
                    let emit_lemma = if piece_lemma == piece_surf {
                        None
                    } else {
                        Some(piece_lemma)
                    };
                    split_out.push(JaSegment {
                        span: Span {
                            start_char: base_char + cur,
                            end_char: base_char + cur + piece_chars,
                        },
                        decided_upos: piece_upos,
                        upos_mask: mask,
                        upos_candidates: mask_to_candidates(mask),
                        lemma: emit_lemma,
                        sem_class: if p_idx == 0 { sem_class } else { None },
                    });
                    cur += piece_chars;
                }
                if pieces_ok && cur == end && !split_out.is_empty() {
                    out.extend(split_out);
                } else {
                    // Safe fallback: emit single span with head lemma.
                    let mask = 1u32 << (Upos::Verb as u8);
                    out.push(JaSegment {
                        span: Span {
                            start_char: base_char + start,
                            end_char: base_char + end,
                        },
                        decided_upos: decided_from_mask(mask),
                        upos_mask: mask,
                        upos_candidates: mask_to_candidates(mask),
                        lemma: Some(dict_lemma),
                        sem_class,
                    });
                }
            }
        }
    }

    out
}

/// Map a single Japanese Joyo/Jinmeiyo shinjitai Han character to its Traditional Han glyph
/// using Unicode-3.0 Unihan `kTraditionalVariant` / JIS X 0208 pure glyph pairs.
///
/// Ambiguous characters where Taiwan `zh-Hant` differs by word (such as `台`, `着`, `弁`, `欠`)
/// and lexical substitutions (such as `駅` -> `站`) are intentionally left unmapped.
pub fn map_ja_shinjitai_char(c: char) -> char {
    match c {
        '亜' => '亞',
        '悪' => '惡',
        '圧' => '壓',
        '囲' => '圍',
        '医' => '醫',
        '壱' => '壹',
        '営' => '營',
        '栄' => '榮',
        '駅' => '驛',
        '閲' => '閱',
        '円' => '圓',
        '塩' => '鹽',
        '縁' => '緣',
        '艶' => '豔',
        '応' => '應',
        '殴' => '毆',
        '桜' => '櫻',
        '奥' => '奧',
        '横' => '橫',
        '温' => '溫',
        '穏' => '穩',
        '仮' => '假',
        '価' => '價',
        '画' => '畫',
        '会' => '會',
        '壊' => '壞',
        '懐' => '懷',
        '絵' => '繪',
        '拡' => '擴',
        '殻' => '殼',
        '覚' => '覺',
        '学' => '學',
        '楽' => '樂',
        '渇' => '渴',
        '巻' => '卷',
        '勧' => '勸',
        '歓' => '歡',
        '観' => '觀',
        '関' => '關',
        '顔' => '顏',
        '気' => '氣',
        '帰' => '歸',
        '亀' => '龜',
        '戯' => '戲',
        '犠' => '犧',
        '旧' => '舊',
        '拠' => '據',
        '挙' => '舉',
        '虚' => '虛',
        '峡' => '峽',
        '狭' => '狹',
        '挟' => '挾',
        '郷' => '鄉',
        '暁' => '曉',
        '区' => '區',
        '駆' => '驅',
        '勲' => '勳',
        '薫' => '薰',
        '径' => '徑',
        '茎' => '莖',
        '恵' => '惠',
        '掲' => '揭',
        '渓' => '溪',
        '経' => '經',
        '継' => '繼',
        '蛍' => '螢',
        '軽' => '輕',
        '鶏' => '雞',
        '芸' => '藝',
        '撃' => '擊',
        '県' => '縣',
        '倹' => '儉',
        '剣' => '劍',
        '圏' => '圈',
        '険' => '險',
        '検' => '檢',
        '権' => '權',
        '献' => '獻',
        '顕' => '顯',
        '験' => '驗',
        '厳' => '嚴',
        '効' => '效',
        '広' => '廣',
        '恒' => '恆',
        '黄' => '黃',
        '鉱' => '礦',
        '号' => '號',
        '国' => '國',
        '黒' => '黑',
        '砕' => '碎',
        '済' => '濟',
        '斉' => '齊',
        '斎' => '齋',
        '剤' => '劑',
        '残' => '殘',
        '参' => '參',
        '惨' => '慘',
        '賛' => '贊',
        '蚕' => '蠶',
        '糸' => '絲',
        '歯' => '齒',
        '児' => '兒',
        '辞' => '辭',
        '湿' => '濕',
        '実' => '實',
        '写' => '寫',
        '舎' => '舍',
        '釈' => '釋',
        '寿' => '壽',
        '収' => '收',
        '渋' => '澀',
        '獣' => '獸',
        '従' => '從',
        '縦' => '縱',
        '粛' => '肅',
        '処' => '處',
        '叙' => '敘',
        '将' => '將',
        '奨' => '獎',
        '焼' => '燒',
        '称' => '稱',
        '証' => '證',
        '乗' => '乘',
        '剰' => '剩',
        '浄' => '淨',
        '状' => '狀',
        '条' => '條',
        '畳' => '疊',
        '嬢' => '孃',
        '譲' => '讓',
        '醸' => '釀',
        '嘱' => '囑',
        '触' => '觸',
        '寝' => '寢',
        '尽' => '盡',
        '図' => '圖',
        '粋' => '粹',
        '酔' => '醉',
        '随' => '隨',
        '髄' => '髓',
        '枢' => '樞',
        '数' => '數',
        '瀬' => '瀨',
        '声' => '聲',
        '静' => '靜',
        '窃' => '竊',
        '摂' => '攝',
        '説' => '說',
        '絶' => '絕',
        '専' => '專',
        '戦' => '戰',
        '浅' => '淺',
        '銭' => '錢',
        '潜' => '潛',
        '繊' => '纖',
        '禅' => '禪',
        '双' => '雙',
        '壮' => '壯',
        '捜' => '搜',
        '挿' => '插',
        '巣' => '巢',
        '争' => '爭',
        '痩' => '瘦',
        '装' => '裝',
        '総' => '總',
        '騒' => '騷',
        '増' => '增',
        '臓' => '臟',
        '蔵' => '藏',
        '属' => '屬',
        '続' => '續',
        '堕' => '墮',
        '体' => '體',
        '対' => '對',
        '帯' => '帶',
        '滞' => '滯',
        '滝' => '瀧',
        '択' => '擇',
        '沢' => '澤',
        '単' => '單',
        '担' => '擔',
        '胆' => '膽',
        '団' => '團',
        '弾' => '彈',
        '断' => '斷',
        '痴' => '癡',
        '遅' => '遲',
        '虫' => '蟲',
        '昼' => '晝',
        '鋳' => '鑄',
        '庁' => '廳',
        '徴' => '徵',
        '聴' => '聽',
        '転' => '轉',
        '鉄' => '鐵',
        '点' => '點',
        '伝' => '傳',
        '党' => '黨',
        '盗' => '盜',
        '灯' => '燈',
        '当' => '當',
        '闘' => '鬥',
        '徳' => '德',
        '独' => '獨',
        '読' => '讀',
        '届' => '屆',
        '縄' => '繩',
        '弐' => '貳',
        '悩' => '惱',
        '脳' => '腦',
        '覇' => '霸',
        '廃' => '廢',
        '拝' => '拜',
        '売' => '賣',
        '麦' => '麥',
        '発' => '發',
        '髪' => '髮',
        '抜' => '拔',
        '晩' => '晚',
        '蛮' => '蠻',
        '浜' => '濱',
        '払' => '拂',
        '仏' => '佛',
        '変' => '變',
        '辺' => '邊',
        '歩' => '步',
        '穂' => '穗',
        '宝' => '寶',
        '豊' => '豐',
        '没' => '沒',
        '毎' => '每',
        '万' => '萬',
        '満' => '滿',
        '黙' => '默',
        '薬' => '藥',
        '訳' => '譯',
        '与' => '與',
        '余' => '餘',
        '誉' => '譽',
        '揺' => '搖',
        '様' => '樣',
        '謡' => '謠',
        '来' => '來',
        '頼' => '賴',
        '乱' => '亂',
        '覧' => '覽',
        '竜' => '龍',
        '両' => '兩',
        '猟' => '獵',
        '緑' => '綠',
        '隣' => '鄰',
        '涙' => '淚',
        '塁' => '壘',
        '励' => '勵',
        '礼' => '禮',
        '霊' => '靈',
        '齢' => '齡',
        '歴' => '歷',
        '暦' => '曆',
        '恋' => '戀',
        '錬' => '鍊',
        '炉' => '爐',
        '労' => '勞',
        '楼' => '樓',
        '禄' => '祿',
        '録' => '錄',
        '湾' => '灣',
        '戸' => '戶',
        '氷' => '冰',
        '啓' => '啟',
        '呉' => '吳',
        '壌' => '壤',
        '姫' => '姬',
        '寛' => '寬',
        '巌' => '巖',
        '弥' => '彌',
        '祷' => '禱',
        '芦' => '蘆',
        '遥' => '遙',
        '鴎' => '鷗',
        '麺' => '麵',
        '麹' => '麴',
        '尭' => '堯',
        '槙' => '槇',
        '曽' => '曾',
        '彦' => '彥',
        '渉' => '涉',
        '聡' => '聰',
        '厘' => '釐',
        '舗' => '鋪',
        '雑' => '雜',
        '産' => '產',
        '値' => '值',
        '隠' => '隱',
        '陥' => '陷',
        '践' => '踐',
        '逓' => '遞',
        '鋭' => '銳',
        '隷' => '隸',
        '頬' => '頰',
        '剥' => '剝',
        '篭' => '籠',
        '歳' => '歲',
        '悦' => '悅',
        '荘' => '莊',
        '諌' => '諫',
        '遡' => '溯',
        '脱' => '脫',
        '査' => '查',
        '税' => '稅',
        '廻' => '迴',
        _ => c,
    }
}

/// Convert Japanese shinjitai characters in `s` to Traditional Han glyphs via
/// [`map_ja_shinjitai_char`].
pub fn map_ja_shinjitai(s: &str) -> String {
    s.chars().map(map_ja_shinjitai_char).collect()
}

#[cfg(test)]
mod meal_saury_segmentation_tests {
    use super::*;

    #[test]
    fn meal_and_cooking_recover_only_the_ambiguous_fish_boundary() {
        for sentence in [
            "夕食にさんまを焼きました。",
            "昼ご飯にさんまを食べました。",
            "朝食にさんまを煮ました。",
        ] {
            let chars: Vec<_> = sentence.chars().collect();
            let segments = segment_ja(&chars, 11);
            let fish = segments
                .iter()
                .position(|s| s.lemma.as_deref() == Some("サンマ"));
            let index = fish.expect(sentence);
            assert_eq!(segments[index].decided_upos, Some(Upos::Noun));
            let surface = |segment: &JaSegment| {
                chars[segment.span.start_char - 11..segment.span.end_char - 11]
                    .iter()
                    .collect::<String>()
            };
            assert_eq!(surface(&segments[index - 1]), "に");
            assert_eq!(surface(&segments[index]), "さんま");
            assert_eq!(surface(&segments[index + 1]), "を");
        }
        for sentence in [
            "明石家さんまがテレビに出ました。",
            "夕食にさんまを見せました。",
            "魚を買って夕食に焼きました。",
        ] {
            let chars: Vec<_> = sentence.chars().collect();
            assert!(
                !segment_ja(&chars, 0)
                    .iter()
                    .any(|s| s.lemma.as_deref() == Some("サンマ"))
            );
        }
    }
}

#[cfg(test)]
mod noon_endpoint_segmentation_tests {
    use super::*;

    #[test]
    fn noon_endpoint_and_deadline_keep_source_spans() {
        for (source, particles) in [
            ("昼までに提出します。", &["昼", "まで", "に"][..]),
            ("昼まで店を開けます。", &["昼", "まで"]),
            ("昼までです。", &["昼", "まで", "です"]),
        ] {
            let chars: Vec<_> = source.chars().collect();
            let base = 11;
            let segments = segment_ja(&chars, base);
            let mut offset = 0;
            for (segment, surface) in segments.iter().zip(particles) {
                let end = offset + surface.chars().count();
                assert_eq!(
                    segment.span,
                    Span {
                        start_char: base + offset,
                        end_char: base + end
                    }
                );
                assert_eq!(chars[offset..end].iter().collect::<String>(), *surface);
                offset = end;
            }
            assert!(segments.len() >= particles.len());
            assert_eq!(segments[1].decided_upos, Some(Upos::Adp));
        }
    }

    #[test]
    fn noon_endpoint_before_a_desired_action_preserves_the_inflection() {
        for (source, continuation) in [
            ("仕事を昼までしたいです。", "たい"),
            ("仕事を昼までしたかったです。", "たかっ"),
            ("勉強を昼までしたくないです。", "たく"),
        ] {
            let chars: Vec<_> = source.chars().collect();
            let segments = segment_ja(&chars, 0);
            let time = source.chars().position(|ch| ch == '昼').unwrap();
            let part: Vec<_> = segments
                .iter()
                .filter(|segment| segment.span.start_char >= time)
                .take(4)
                .collect();
            let surfaces: Vec<String> = part
                .iter()
                .map(|segment| {
                    chars[segment.span.start_char..segment.span.end_char]
                        .iter()
                        .collect()
                })
                .collect();
            assert_eq!(surfaces, ["昼", "まで", "し", continuation], "{source}");
            assert_eq!(part[1].decided_upos, Some(Upos::Adp));
            assert_eq!(part[2].lemma.as_deref(), Some("する"));
            assert_eq!(part[3].decided_upos, Some(Upos::Aux));
        }
    }

    #[test]
    fn daytime_and_explicit_boundaries_keep_their_lexical_reading() {
        for (source, base) in [
            ("昼まです。", 0),
            ("昼までも暗いです。", 0),
            ("昼までした。", 0),
            ("昼までは明るいです。", 0),
            ("昼でなく、昼まではない。", 5),
            ("昼までございます。", 0),
            ("昼まに会います。", 0),
            ("昼ま で働きます。", 0),
            ("「昼ま」で働きます。", 1),
            ("昼まで、もう一方は夜でした。", 0),
        ] {
            let chars: Vec<_> = source.chars().collect();
            let segments = segment_ja(&chars, 0);
            assert!(
                segments.iter().any(|segment| {
                    segment.span
                        == Span {
                            start_char: base,
                            end_char: base + 2,
                        }
                }),
                "{source}"
            );
        }
        let chars: Vec<_> = "昼までに出します。".chars().collect();
        let custom = ["昼ま".to_owned()];
        let segments = segment_ja_with_lexicon(&chars, 0, &custom);
        assert_eq!(
            segments[0].span,
            Span {
                start_char: 0,
                end_char: 2
            }
        );
    }
}

#[cfg(test)]
mod finite_polite_segmentation_tests {
    use super::*;

    #[test]
    fn existing_finite_inflection_wins_only_at_clause_end() {
        for source in ["先生は授業を始めます。", "先生は授業を始めますか。"]
        {
            let chars: Vec<_> = source.chars().collect();
            let segments = segment_ja(&chars, 0);
            let stem = segments.iter().find(|s| s.span.start_char == 6).unwrap();
            assert_eq!(stem.span.end_char, 8);
            assert_eq!(stem.decided_upos, Some(Upos::Verb));
            assert_eq!(stem.lemma.as_deref(), Some("始める"));
            let aux = segments.iter().find(|s| s.span.start_char == 8).unwrap();
            assert_eq!(aux.span.end_char, 10);
            assert_eq!(aux.decided_upos, Some(Upos::Aux));
        }
    }

    #[test]
    fn nominal_and_custom_boundaries_are_not_reclassified() {
        for source in ["本の始めは大切です。", "私は初めに名前を書きます。"]
        {
            let chars: Vec<_> = source.chars().collect();
            let segments = segment_ja(&chars, 0);
            let nominal = segments.iter().find(|s| s.span.start_char == 2).unwrap();
            assert_ne!(nominal.decided_upos, Some(Upos::Verb));
        }
        let chars: Vec<_> = "始めます。".chars().collect();
        let segments = segment_ja_with_lexicon(&chars, 0, &["始めます".to_owned()]);
        assert!(segments.iter().any(|s| s.span
            == Span {
                start_char: 0,
                end_char: 4
            }));
        let segments = segment_ja_with_lexicon(&chars, 0, &["始め".to_owned()]);
        let stem = segments.iter().find(|s| s.span.start_char == 0).unwrap();
        assert_ne!(stem.decided_upos, Some(Upos::Verb));
        let connective: Vec<_> = "始めますから".chars().collect();
        let segments = segment_ja(&connective, 0);
        assert_ne!(segments[0].decided_upos, Some(Upos::Verb));
        let two_sentences: Vec<_> = "始めます。続けます。".chars().collect();
        let segments = segment_ja(&two_sentences, 0);
        assert_eq!(segments[0].decided_upos, Some(Upos::Verb));
    }
}

#[cfg(test)]
mod hagaki_topic_segmentation_tests {
    use super::*;

    fn select_hagaki_topic(
        parts: &[&str],
        suffix: &str,
        custom_terms: &[(&str, usize)],
    ) -> Option<(String, usize)> {
        select_hagaki_topic_with_context(parts, suffix, custom_terms, "")
    }

    fn select_hagaki_topic_with_context(
        parts: &[&str],
        suffix: &str,
        custom_terms: &[(&str, usize)],
        following_text: &str,
    ) -> Option<(String, usize)> {
        let text = parts.concat() + suffix;
        let byte_offs: Vec<_> = text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain(std::iter::once(text.len()))
            .collect();
        let mut start = 0;
        let mut path = Vec::new();
        for part in parts {
            let len_chars = part.chars().count();
            path.push((
                start,
                start + len_chars,
                BackEdge {
                    len_chars,
                    kind: EdgeKind::Lexicon,
                },
            ));
            start += len_chars;
        }
        resolve_hagaki_topic(&mut path, &text, &byte_offs, custom_terms, following_text);
        path.into_iter().find_map(|(_, end, edge)| {
            if let EdgeKind::HagakiTopic(lemma) = edge.kind {
                Some((lemma, end))
            } else {
                None
            }
        })
    }

    #[test]
    fn human_topic_keeps_its_particle_before_childhood_and_copulas() {
        for (person, suffix) in [
            ("彼", "の頃から走っていた。"),
            ("私", "のころからここに住んでいます。"),
            ("僕", "の時に泳ぎを覚えた。"),
            ("中村", "のときに絵を習った。"),
            ("彼女", "だった。"),
            ("彼", "じゃないよ。"),
            ("彼女", "ではないよね。"),
            ("僕", "じゃなかったか。"),
            ("兄", "のころ、雨でも外で遊んだ。"),
            ("祖母", "の頃に川で泳いだ。"),
            ("娘", "ではないよ。"),
            ("友達", "じゃないよ。"),
            ("学生", "のときにサッカーを始めた。"),
        ] {
            assert!(
                select_hagaki_topic(&[person, "はがき"], suffix, &[]).is_some(),
                "{person}はがき{suffix}"
            );
        }

        let [topic, noun] = hagaki_topic_segments(12, 15, "ガキ");
        assert_eq!((topic.span.start_char, topic.span.end_char), (12, 13));
        assert_eq!(topic.decided_upos, Some(Upos::Adp));
        assert_eq!((noun.span.start_char, noun.span.end_char), (13, 15));
        assert_eq!(noun.decided_upos, Some(Upos::Noun));
        assert_eq!(noun.lemma.as_deref(), Some("ガキ"));
    }

    #[test]
    fn reads_a_human_topic_across_honorifics_reports_and_contrast() {
        assert!(contrasts_with_current_person(
            "",
            "昔",
            "だった",
            "。今は大人です。"
        ));
        assert!(!contrasts_with_current_person(
            "",
            "昔",
            "だった",
            "。今は封書です。"
        ));
        assert!(!contrasts_with_current_person(
            "",
            "昔",
            "だった",
            "。\n今は大人です。"
        ));
        assert!(contrasts_with_current_person(
            "",
            "昔",
            "だったが",
            " 今は父親だ。"
        ));
        assert!(!contrasts_with_current_person(
            "",
            "昔",
            "だったが",
            "\n今は父親だ。"
        ));
        assert!(contrasts_with_current_person(
            "",
            "昔",
            "だったが",
            "、今は父親だ。"
        ));
        assert!(!contrasts_with_current_person(
            "",
            "昔",
            "だったが",
            "。今は父親だ。"
        ));
        assert!(!contrasts_with_current_person(
            "",
            "昔",
            "だったが",
            "、今は封書だ。"
        ));
        for (prefix, suffix) in [
            (&["伯母", "はがき"][..], "のころから港で働いた。"),
            (&["田中", "さん", "はがき"][..], "のころから泳いだ。"),
            (&["叔父", "はがき"][..], "ではなかった。"),
            (&["彼女", "はがき"][..], "だったと話した。"),
            (&["昔", "はがき"][..], "だったが、今は父親だ。"),
            (&["その", "生徒", "はがき"][..], "のころ、自転車に乗った。"),
            (&["その", "男", "はがき"][..], "ではありません。"),
            (&["太", "郎", "はがき"][..], "のころ、川で泳いだ。"),
            (&["一", "郎", "はがき"][..], "の頃に本を読み始めた。"),
            (&["店長", "はがき"][..], "のころから野球が好きでした。"),
            (&["隣", "人", "はがき"][..], "じゃありません。"),
            (&["彼", "はがき"][..], "ではありませんでした。"),
            (&["彼女", "はがき"][..], "じゃないです。"),
            (&["配達", "員", "はがき"][..], "の頃からここに住んだ。"),
            (&["優", "子", "はがき"][..], "のころ、泳いだ。"),
            (&["同", "僚", "はがき"][..], "のころ、自転車に乗った。"),
        ] {
            let end = prefix.iter().map(|part| part.chars().count()).sum();
            assert_eq!(
                select_hagaki_topic(prefix, suffix, &[]),
                Some(("ガキ".into(), end)),
                "{prefix:?}{suffix}"
            );
        }
        assert_eq!(
            select_hagaki_topic(&["弟", "はがき", "大将"], "だったそうです。", &[]),
            Some(("ガキ大将".into(), 6))
        );
        assert_eq!(
            select_hagaki_topic(
                &["弟", "はがき", "大将"],
                "だったそうです。",
                &[("がき大将", 4)]
            ),
            None
        );
    }

    #[test]
    fn later_age_predicate_resolves_only_compatible_childhood_topic() {
        for (parts, suffix, next, expected) in [
            (
                &["叔母", "も", "昔", "はがき"][..],
                "だった",
                "。今は叔母も大人です",
                true,
            ),
            (
                &["兄", "は", "かつて", "はがき"][..],
                "でした",
                "。現在は兄が立派な大人です",
                true,
            ),
            (
                &["あの", "店員", "も", "昔", "はがき"][..],
                "ではありませんでした",
                "。礼儀正しい子でした",
                true,
            ),
            (
                &["駅員", "も", "昔", "はがき"][..],
                "じゃなかった",
                "。駅員はおとなしい子でした",
                true,
            ),
            (
                &["父", "も", "昔", "はがき"][..],
                "だった",
                "。今は母も立派な大人です",
                false,
            ),
            (
                &["私", "も", "昔", "はがき"][..],
                "でした",
                "。今は先生です",
                false,
            ),
            (
                &["母", "も", "昔", "はがき"][..],
                "を買っていた",
                "。今は母も大人です",
                false,
            ),
            (
                &["母", "も", "昔", "はがき"][..],
                "ではなかった",
                "。妹もおとなしい子でした",
                false,
            ),
            (
                &["母", "も", "昔", "はがき"][..],
                "だった",
                "。\n今は母も大人です",
                false,
            ),
            (
                &["それ", "は", "昔", "はがき"][..],
                "だった",
                "。今は大人です",
                false,
            ),
        ] {
            assert_eq!(
                select_hagaki_topic_with_context(parts, suffix, &[], next).is_some(),
                expected,
                "{parts:?} {suffix} {next}",
            );
        }
        assert_eq!(
            select_hagaki_topic_with_context(
                &["叔母", "も", "昔", "はがき"],
                "だった",
                &[("はがき", 3)],
                "。今は叔母も大人です",
            ),
            None
        );
    }

    #[test]
    fn postcard_and_ambiguous_readings_keep_the_selected_word() {
        for (previous, suffix) in [
            ("と", "を送りました。"),
            ("、", "を送った。"),
            ("は", "の表に住所を書いた。"),
            ("新しい", "の束を買いました。"),
            ("これ", "ですか。"),
            ("これ", "ではないよ。"),
            ("これ", "ではありません。"),
            ("返答", "じゃありませんでした。"),
            ("身長", "のころに記録を書きました。"),
            ("昔", "だった。"),
            ("昔", "だったが、今は封書だ。"),
            ("それ", "だったと説明しました。"),
            ("彼", "の表を見た。"),
            ("兄", "の表に住所を書いた。"),
        ] {
            assert!(
                select_hagaki_topic(&[previous, "はがき"], suffix, &[]).is_none(),
                "{previous}はがき{suffix}"
            );
        }
        for term in [("はがき", 3), ("彼はがき", 4), ("がきの", 3)] {
            assert!(
                select_hagaki_topic(&["彼", "はがき"], "の頃に絵を習った。", &[term]).is_none(),
                "{term:?}"
            );
        }
        assert_eq!(
            select_hagaki_topic(&["二", "人", "はがき"], "でした。", &[]),
            None
        );
    }
}

#[cfg(test)]
mod polite_passive_segmentation_tests {
    use super::*;

    #[test]
    fn dictionary_backed_godan_passive_polite_negative_keeps_voice_and_spans() {
        let source: Vec<_> = "会われません。".chars().collect();
        let segments = segment_ja(&source, 0);
        let actual: Vec<_> = segments
            .iter()
            .map(|s| {
                (
                    source[s.span.start_char..s.span.end_char]
                        .iter()
                        .collect::<String>(),
                    s.lemma.as_deref(),
                    s.decided_upos,
                )
            })
            .collect();
        assert_eq!(
            actual,
            vec![
                ("会わ".into(), Some("会う"), Some(Upos::Verb)),
                ("れ".into(), Some("れる"), Some(Upos::Aux)),
                ("ませ".into(), Some("ます"), Some(Upos::Aux)),
                ("ん".into(), None, Some(Upos::Aux)),
                ("。".into(), None, None),
            ]
        );
        let partial: Vec<_> = "会われません".chars().collect();
        assert!(
            !segment_ja(&partial, 0)
                .iter()
                .any(|s| s.lemma.as_deref() == Some("会う"))
        );
        let locked = segment_ja_with_lexicon(&source, 0, &["会われません".into()]);
        assert!(!locked.iter().any(|s| s.lemma.as_deref() == Some("会う")));
        let conditional: Vec<_> = "ならわれません。".chars().collect();
        let segments = segment_ja(&conditional, 0);
        assert_eq!(segments[0].decided_upos, Some(Upos::Sconj));
        assert!(
            !segments
                .iter()
                .any(|s| s.lemma.as_deref() == Some("ならう"))
        );
    }
}
