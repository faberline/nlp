//! Direct prohibitions with a sentence-final な (`走るな` means "do not run").
//!
//! Only a verb in its dictionary form takes this な. The exclamatory or
//! confirming な (`いいな`, `行くなあ`, `雨が降るな`, `よく食べるな`) and the
//! adnominal な (`静かなところ`) keep their reading.
use std::ops::Range;

use faberline_nlp::Span;
use faberline_nlp::doc::{Document, Upos};
use faberline_nlp::lexicon::{SemanticClass, lookup_ja};

use super::{Atom, ClauseAlignment};

/// Dependency label set on the な of a direct prohibition.
pub(super) const PROHIBITIVE: &str = "ja:prohibitive";

/// Verbs that describe an event or state nobody can be told to stop.
const NON_VOLITIONAL: &[&str] = &[
    "降る",
    "晴れる",
    "曇る",
    "ある",
    "いる",
    "おる",
    "てる",
    "でる",
    "できる",
    "出来る",
    "わかる",
    "分かる",
    "見える",
    "聞こえる",
    "困る",
    "違う",
    "助かる",
    "似合う",
    "要る",
    "しれる",
];

/// Potential forms of common verbs. Without an object, `読めるな` remarks on an
/// ability.
const POTENTIAL: &[&str] = &[
    "読める",
    "書ける",
    "行ける",
    "飲める",
    "歩ける",
    "走れる",
    "泳げる",
    "話せる",
    "聞ける",
    "言える",
    "買える",
    "使える",
    "作れる",
    "立てる",
    "会える",
    "帰れる",
    "乗れる",
    "持てる",
    "待てる",
    "呼べる",
    "遊べる",
    "休める",
    "働ける",
    "弾ける",
    "歌える",
    "描ける",
    "撮れる",
    "勝てる",
];

/// Adverbs that turn the sentence into a remark about what someone does.
const REMARK_ADVERBS: &[&str] = &[
    "よく",
    "すごく",
    "ずいぶん",
    "随分",
    "なかなか",
    "結構",
    "けっこう",
    "そろそろ",
    "きっと",
    "たぶん",
    "多分",
    "やけに",
    "本当に",
    "ほんとに",
    "ほんとうに",
    "相変わらず",
];

const SPEECH_VERBS: &[&str] = &["言う", "いう", "伝える", "注意する", "叱る", "命じる"];

fn source(chars: &[char], atom: &Atom) -> String {
    chars
        .get(atom.span.start_char..atom.span.end_char)
        .map(|slice| slice.iter().collect())
        .unwrap_or_default()
}

fn is_dictionary_form(surface: &str) -> bool {
    surface
        .chars()
        .last()
        .is_some_and(|c| "うくぐすつぬぶむる".contains(c))
}

fn is_closing(atom: &Atom) -> bool {
    !atom.is_locked
        && matches!(
            atom.surface.as_str(),
            "。" | "．" | "." | "！" | "!" | "…" | "、" | "」" | "』"
        )
}

/// 行こう and 帰ろう end in う without being a dictionary form.
fn is_volitional(surface: &str) -> bool {
    let mut chars = surface.chars().rev();
    chars.next() == Some('う')
        && chars
            .next()
            .is_some_and(|c| "おこごそぞとどのほぼぽもよろ".contains(c))
}

/// Whether the text after な ends the command or reports it.
fn ends_command(rest: &[Atom]) -> bool {
    let Some(next) = rest.first() else {
        return true;
    };
    if is_closing(next) {
        return true;
    }
    match next.surface.as_str() {
        "よ" => rest.get(1).is_none_or(is_closing),
        "と" => rest[1..].iter().any(is_speech_verb),
        _ => false,
    }
}

fn is_speech_verb(atom: &Atom) -> bool {
    let lemma = atom.lemma.as_deref().unwrap_or(&atom.surface);
    SPEECH_VERBS.contains(&lemma) || matches!(atom.surface.as_str(), "言い" | "言っ" | "言わ")
}

/// The dictionary form of the verb before な and the index of its first atom.
fn verb_before(atoms: &[Atom], chars: &[char], na: usize) -> Option<(usize, String)> {
    let last = na.checked_sub(1)?;
    let atom = &atoms[last];
    if atom.span.end_char != atoms[na].span.start_char {
        return None;
    }
    let surface = source(chars, atom);
    if !is_dictionary_form(&surface) {
        return None;
    }
    // A verb stem split from its inflection: 開け + る, 騙さ + れる.
    if !atom.is_locked
        && atom.upos == Some(Upos::Aux)
        && matches!(
            surface.as_str(),
            "る" | "れる" | "られる" | "せる" | "させる"
        )
    {
        let stem = last.checked_sub(1).map(|i| &atoms[i])?;
        if stem.upos != Some(Upos::Verb) || stem.span.end_char != atom.span.start_char {
            return None;
        }
        return Some((last - 1, source(chars, stem) + &surface));
    }
    // The auxiliary う of だろうな and the volitional 帰ろうな command nothing.
    let inflected = atom.lemma.as_ref().is_some_and(|lemma| *lemma != surface);
    (atom.is_locked || (atom.upos == Some(Upos::Verb) && !inflected && !is_volitional(&surface)))
        .then_some((last, surface))
}

fn is_remark(atoms: &[Atom], chars: &[char], start: usize, verb: &str) -> bool {
    if NON_VOLITIONAL.contains(&verb) {
        return true;
    }
    let head = atoms[start].doc_tok_idx;
    let before: Vec<String> = atoms[..start].iter().map(|a| source(chars, a)).collect();
    let previous = before.last().map(String::as_str);
    if before.iter().any(|w| REMARK_ADVERBS.contains(&w.as_str())) {
        return true;
    }
    // そう思うな / 〜と思うな state an opinion.
    if verb == "思う" && matches!(previous, Some("と" | "そう")) {
        return true;
    }
    if verb == "なる"
        && !(previous == Some("に")
            && before.len() >= 2
            && matches!(
                before[before.len() - 2].as_str(),
                "邪魔" | "迷惑" | "言いなり"
            ))
    {
        return true;
    }
    let has_object = before.iter().any(|w| w == "を");
    if !has_object && POTENTIAL.contains(&verb) {
        return true;
    }
    // A が subject of the verb itself reports an observation: 音がするな.
    atoms[..start].windows(2).any(|pair| {
        pair[0].head == head && pair[0].deprel == "nsubj" && source(chars, &pair[1]) == "が"
    })
}

/// `山を下る` under a prohibition means coming off the mountain (下山). The
/// general sense of 下る (flowing downstream) does not fit a command to a person.
fn join_mountain_descent(atoms: &mut Vec<Atom>, chars: &[char], verb: usize) -> bool {
    let Some(start) = verb.checked_sub(2) else {
        return false;
    };
    if atoms[start..=verb].iter().any(|a| a.is_locked)
        || source(chars, &atoms[start]) != "山"
        || source(chars, &atoms[start + 1]) != "を"
        || !matches!(
            source(chars, &atoms[verb]).as_str(),
            "下る" | "下りる" | "降りる"
        )
    {
        return false;
    }
    let mut joined = atoms[verb].clone();
    joined.span.start_char = atoms[start].span.start_char;
    joined.surface = "下山".to_owned();
    joined.lemma = Some("下山".to_owned());
    atoms.splice(start..=verb, [joined]);
    true
}

/// Label every prohibitive な and join a split verb so its lexicon entry is used.
pub(super) fn mark(atoms: &mut Vec<Atom>, chars: &[char]) {
    let mut index = 0;
    while index < atoms.len() {
        let atom = &atoms[index];
        if atom.is_locked || atom.surface != "な" || !ends_command(&atoms[index + 1..]) {
            index += 1;
            continue;
        }
        let Some((start, verb)) = verb_before(atoms, chars, index) else {
            index += 1;
            continue;
        };
        if is_remark(atoms, chars, start, &verb) {
            index += 1;
            continue;
        }
        atoms[index].deprel = PROHIBITIVE.to_owned();
        // Passive and causative stay split: their auxiliary carries the voice.
        if start + 2 == index
            && atoms[start + 1].surface == "る"
            && !atoms[start].is_locked
            && lookup_ja(&verb).is_some()
        {
            atoms[start].span.end_char = atoms[start + 1].span.end_char;
            atoms[start].surface.clone_from(&verb);
            atoms[start].lemma = Some(verb);
            atoms.remove(start + 1);
            index -= 1;
        }
        if join_mountain_descent(atoms, chars, index - 1) {
            index -= 2;
        }
        index += 1;
    }
}

/// Whether a noun phrase names a person who can receive a command.
pub(super) fn is_person(atom: &Atom, chars: &[char]) -> bool {
    let word = source(chars, atom);
    atom.lemma.as_deref() == Some(super::LOCKED_RESIDENT_ATOM)
        || matches!(word.as_str(), "さん" | "くん" | "ちゃん" | "たち")
        || matches!(
            word.as_str(),
            "私" | "僕" | "彼" | "彼女" | "みんな" | "皆" | "子供" | "子ども"
        )
        || matches!(
            word.as_str(),
            "学生"
                | "生徒"
                | "弟"
                | "妹"
                | "兄"
                | "姉"
                | "娘"
                | "息子"
                | "部下"
                | "客"
                | "乗客"
                | "友達"
                | "友だち"
                | "同僚"
                | "社員"
                | "患者"
        )
        || lookup_ja(&word).is_some_and(|entry| entry.sem_class == Some(SemanticClass::Person))
}

/// The parts of a sentence whose prohibition is reported or has a time limit.
#[derive(Debug, Default)]
pub(super) struct Parts {
    topic: Option<Range<usize>>,
    addressee: Option<Range<usize>>,
    limit: Option<Range<usize>>,
    /// A quoted command that carries its own time limit.
    quoted: bool,
    /// The clause before があるまで: its condition is "there is X".
    limit_exists: bool,
    command: Range<usize>,
    reported: bool,
}

impl Parts {
    pub(super) fn assemble(&self, translate: &mut dyn FnMut(Range<usize>) -> String) -> String {
        let mut out = String::new();
        if let Some(limit) = &self.limit {
            if self.limit_exists {
                out.push('有');
            }
            out.push_str(&translate(limit.clone()));
            out.push_str("之前");
        }
        if let Some(topic) = &self.topic {
            out.push_str(&translate(topic.clone()));
        }
        if self.quoted {
            if let Some(addressee) = &self.addressee {
                out.push('對');
                out.push_str(&translate(addressee.clone()));
            }
            out.push_str("說「");
            out.push_str(&translate(self.command.clone()));
            out.push_str("」。");
            return out;
        }
        if self.reported {
            match &self.addressee {
                Some(addressee) => {
                    out.push('叫');
                    out.push_str(&translate(addressee.clone()));
                }
                None => out.push('說'),
            }
        }
        out.push_str(&translate(self.command.clone()));
        out.push('。');
        out
    }
}

/// Recognize `[X は] [Y に] … Vな と言う` and `[X は] … まで、… Vな`.
/// Anything with quotes or a second clause boundary stays in the ordinary path.
pub(super) fn split(atoms: &[Atom], chars: &[char]) -> Option<Parts> {
    let na = atoms.iter().position(|a| a.deprel == PROHIBITIVE)?;
    let text: Vec<String> = atoms.iter().map(|a| source(chars, a)).collect();
    if text
        .iter()
        .any(|w| matches!(w.as_str(), "「" | "」" | "『" | "』"))
    {
        return split_quoted(atoms, chars, &text, na);
    }
    let mut tail = na + 1;
    if text.get(tail).is_some_and(|w| w == "よ") {
        tail += 1;
    }
    let reported = text.get(tail).is_some_and(|w| w == "と");
    if reported {
        // Only a plain "X said (to Y)": passive or further clauses are not handled.
        let rest = &atoms[tail + 1..];
        let verb = rest.first()?;
        let inflection = rest[1..].iter().all(|a| {
            a.upos == Some(Upos::Aux) || is_closing(a) || matches!(a.surface.as_str(), "た" | "て")
        });
        if !is_speech_verb(verb) || !inflection || text[tail + 1..].iter().any(|w| w == "れ") {
            return None;
        }
    } else if !atoms[tail..].iter().all(is_closing) {
        return None;
    }

    let mut parts = Parts {
        reported,
        ..Parts::default()
    };
    let mut start = 0;
    if let Some(topic) = text[..na].iter().position(|w| w == "は")
        && topic > 0
    {
        parts.topic = Some(0..topic);
        start = topic + 1;
        if text.get(start).is_some_and(|w| w == "、") {
            start += 1;
        }
    }
    if reported
        && let Some(ni) = text[start..na]
            .iter()
            .position(|w| w == "に")
            .map(|i| i + start)
        && ni > start
        && is_person(&atoms[ni - 1], chars)
    {
        parts.addressee = Some(start..ni);
        start = ni + 1;
    }
    if let Some(made) = text[start..na]
        .iter()
        .position(|w| w == "まで")
        .map(|i| i + start)
        && made > start
        && matches!(atoms[made - 1].upos, Some(Upos::Verb | Upos::Aux))
    {
        let mut limit = start..made;
        if limit.len() >= 3 && text[made - 1] == "ある" && text[made - 2] == "が" {
            limit.end = made - 2;
            parts.limit_exists = true;
        }
        parts.limit = Some(limit);
        start = made + 1;
        if text.get(start).is_some_and(|w| w == "、") {
            start += 1;
        }
    }
    if !parts.reported && parts.limit.is_none() {
        return None;
    }
    if start >= na {
        return None;
    }
    parts.command = start..na + 1;
    Some(parts)
}

/// `X は Y に「…まで…な」と言う`. A quote without a time limit keeps its
/// ordinary rendering.
fn split_quoted(atoms: &[Atom], chars: &[char], text: &[String], na: usize) -> Option<Parts> {
    let open = text[..na]
        .iter()
        .position(|w| matches!(w.as_str(), "「" | "『"))?;
    let mut tail = na + 1;
    if text.get(tail).is_some_and(|w| w == "よ") {
        tail += 1;
    }
    if !text
        .get(tail)
        .is_some_and(|w| matches!(w.as_str(), "」" | "』"))
        || !text.get(tail + 1).is_some_and(|w| w == "と")
        || !atoms.get(tail + 2).is_some_and(is_speech_verb)
        || !text[open + 1..na].iter().any(|w| w == "まで")
    {
        return None;
    }
    let mut parts = Parts {
        quoted: true,
        command: open + 1..na + 1,
        ..Parts::default()
    };
    let mut start = 0;
    if let Some(topic) = text[..open].iter().position(|w| w == "は")
        && topic > 0
    {
        parts.topic = Some(0..topic);
        start = topic + 1;
    }
    if start < open {
        // Only a person before に may stand between the speaker and the quote.
        if text[open - 1] != "に" || open < start + 2 || !is_person(&atoms[open - 2], chars) {
            return None;
        }
        parts.addressee = Some(start..open - 1);
    }
    Some(parts)
}

pub(super) fn align(
    doc: &Document,
    sentence: usize,
    text: String,
) -> (String, Vec<ClauseAlignment>) {
    let source_span: Span = doc.segmentation.sentences[sentence].span;
    let clause = doc
        .segmentation
        .clauses
        .iter()
        .position(|clause| clause.sentence == sentence);
    let alignments = clause
        .map(|clause| ClauseAlignment {
            clause,
            sentence,
            source_span,
            target_span: Span {
                start_char: 0,
                end_char: text.chars().count(),
            },
        })
        .into_iter()
        .collect();
    (text, alignments)
}
