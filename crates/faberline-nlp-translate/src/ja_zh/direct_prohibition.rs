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
    "眠れる",
    "いける",
    "泣ける",
    "笑える",
    "呆れる",
    "痺れる",
    "しびれる",
    "燃える",
    "売れる",
    "壊れる",
    "効く",
    "冷え込む",
    "始まる",
    "繁盛する",
    "回復する",
    "感動する",
    "優勝する",
];

/// Potential forms of common verbs: `読めるな` remarks on an ability.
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
    "相変わらず",
    "いつも",
    "すぐ",
    "もうすぐ",
    "なるほど",
];

/// Adverbs that already carry a negative reading of their own.
const NEGATIVE_ADVERBS: &[&str] = &["二度と", "あまり", "一度も"];

const SPEECH_VERBS: &[&str] = &[
    "言う",
    "いう",
    "伝える",
    "注意する",
    "叱る",
    "命じる",
    "叫ぶ",
    "怒鳴る",
    "頼む",
    "命令する",
    "指示する",
    "警告する",
    "忠告する",
    "諭す",
    "呼びかける",
    "言い聞かせる",
];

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
        && !atom.surface.is_empty()
        && atom.surface.chars().all(|c| "。．.！!…、」』".contains(c))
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
        "よ" | "ね" | "ぞ" => ends_command(&rest[1..]),
        // よな closes like よ.
        "な" => rest.get(1).is_none_or(is_closing),
        "と" => rest[1..].iter().any(is_speech_verb),
        _ => false,
    }
}

fn is_speech_verb(atom: &Atom) -> bool {
    let lemma = atom.lemma.as_deref().unwrap_or(&atom.surface);
    SPEECH_VERBS.contains(&lemma)
        || matches!(
            atom.surface.as_str(),
            "命令"
                | "指示"
                | "警告"
                | "忠告"
                | "言い"
                | "言っ"
                | "言わ"
                | "叫び"
                | "叫ん"
                | "怒鳴り"
                | "怒鳴っ"
                | "頼み"
                | "頼ん"
        )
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
            "る" | "れる" | "られる" | "せる" | "させる" | "すぎる" | "過ぎる" | "しまう"
        )
    {
        let mut first = last.checked_sub(1)?;
        // 忘れてしまう: the verb is before て.
        if surface == "しまう" && source(chars, &atoms[first]) == "て" {
            first = first.checked_sub(1)?;
        }
        let stem = &atoms[first];
        if stem.upos != Some(Upos::Verb) {
            return None;
        }
        return Some((first, source(chars, stem) + &surface));
    }
    // The auxiliary う of だろうな and the volitional 帰ろうな command nothing.
    let inflected = atom.lemma.as_ref().is_some_and(|lemma| *lemma != surface);
    (atom.is_locked || (atom.upos == Some(Upos::Verb) && !inflected && !is_volitional(&surface)))
        .then_some((last, surface))
}

/// The first atom of the clause that ends at `end`.
fn clause_start(text: &[String], end: usize) -> usize {
    (0..end)
        .rev()
        .find(|&i| {
            matches!(
                text[i].as_str(),
                "、" | "まで" | "ば" | "ら" | "なら" | "から" | "ので" | "のに" | "けど"
            ) || text[i] == "も" && i > 0 && matches!(text[i - 1].as_str(), "て" | "で")
        })
        .map_or(0, |i| i + 1)
}

fn is_remark(atoms: &[Atom], chars: &[char], start: usize, na: usize, verb: &str) -> bool {
    let text: Vec<String> = atoms.iter().map(|a| source(chars, a)).collect();
    // 繁盛するな: the noun belongs to the verb.
    let compound = (verb == "する" && start > 0 && atoms[start - 1].deprel == "compound")
        .then(|| format!("{}{verb}", text[start - 1]));
    let verb = compound.as_deref().unwrap_or(verb);
    if NON_VOLITIONAL.contains(&verb) || POTENTIAL.contains(&verb) {
        return true;
    }
    let clause = clause_start(&text, start);
    let near = &text[clause..start];
    let previous = near.last().map(String::as_str);
    let reported = text.get(na + 1).is_some_and(|w| w == "と");
    if near
        .iter()
        .chain(&text[na + 1..])
        .any(|w| REMARK_ADVERBS.contains(&w.as_str()))
        || near.windows(2).any(|w| w[0] == "これ" && w[1] == "で")
    {
        return true;
    }
    // 彼はすぐ怒るな talks about someone who is not there.
    if !reported
        && near.windows(2).any(|w| {
            matches!(w[0].as_str(), "彼" | "彼女" | "彼ら" | "あいつ")
                && matches!(w[1].as_str(), "は" | "も")
        })
    {
        return true;
    }
    // 私はここで待つな: the speaker is nobody's listener.
    if !reported
        && near.windows(2).any(|w| {
            matches!(w[0].as_str(), "私" | "わたし" | "僕" | "俺" | "わたくし")
                && matches!(w[1].as_str(), "は" | "も")
        })
    {
        return true;
    }
    // そう思うな / 〜と思うな state an opinion.
    if verb == "思う" && matches!(previous, Some("と" | "そう")) {
        return true;
    }
    if verb == "なる"
        && !(previous == Some("に")
            && near.len() >= 2
            && matches!(near[near.len() - 2].as_str(), "邪魔" | "迷惑" | "言いなり"))
    {
        return true;
    }
    // Without an object, 立てる is the potential of 立つ.
    if verb == "立てる" && !near.iter().any(|w| w == "を") {
        return true;
    }
    // A が subject reports an observation (音がするな), unless it is the
    // listener (お前が言うな).
    near.windows(2).any(|w| {
        w[1] == "が"
            && !matches!(
                w[0].as_str(),
                "君" | "きみ" | "お前" | "おまえ" | "あなた" | "あんた"
            )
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
/// A sentence whose 不要 would land on the wrong verb is left as it is.
pub(super) fn mark(atoms: &mut Vec<Atom>, chars: &[char]) {
    let mut marked = atoms.clone();
    label(&mut marked, chars);
    if placeable(&marked, chars) {
        *atoms = marked;
    }
}

fn placeable(atoms: &[Atom], chars: &[char]) -> bool {
    let Some(na) = atoms.iter().position(|a| a.deprel == PROHIBITIVE) else {
        return false;
    };
    let text: Vec<String> = atoms.iter().map(|a| source(chars, a)).collect();
    if text.iter().any(|w| NEGATIVE_ADVERBS.contains(&w.as_str())) {
        return false;
    }
    let open = text[..na]
        .iter()
        .rposition(|w| matches!(w.as_str(), "「" | "『"));
    let has_limit = (open.map_or(1, |i| i + 2)..na)
        .any(|i| text[i] == "まで" && matches!(atoms[i - 1].upos, Some(Upos::Verb | Upos::Aux)));
    // Outside a quote, と reports the command and only `split` can place it.
    // 走るな、と彼は言った has its と after a comma.
    let reported = open.is_none() && text[na + 1..].iter().any(|w| w == "と");
    !(has_limit || reported) || split(atoms, chars).is_some()
}

/// Nothing but the inflection of a plain "said" follows the speech verb.
fn plain_report(atoms: &[Atom], chars: &[char], verb: usize) -> bool {
    atoms.get(verb).is_some_and(is_speech_verb)
        && atoms[verb + 1..].iter().all(|a| {
            is_closing(a)
                || matches!(
                    source(chars, a).as_str(),
                    "し" | "た"
                        | "まし"
                        | "ます"
                        | "ました"
                        | "て"
                        | "い"
                        | "いる"
                        | "いた"
                        | "てる"
                )
        })
}

/// Split what stands before に into the words about the speech and the noun
/// phrase of the person told. Returns where that phrase starts.
fn addressee(atoms: &[Atom], chars: &[char], range: Range<usize>) -> Option<usize> {
    let head = range.end.checked_sub(1)?;
    if head < range.start {
        return None;
    }
    let mut noun = head;
    while noun > range.start && atoms[noun - 1].deprel == "compound" {
        noun -= 1;
    }
    let word: String = atoms[noun..=head]
        .iter()
        .map(|a| source(chars, a))
        .collect();
    // 患者, 記者, 担当者, 店員: the last character names a person.
    let compound_person =
        word.chars().count() > 1 && (word.ends_with(['者', '員']) || is_person_word(&word));
    if !is_person(&atoms[head], chars) && !compound_person {
        return None;
    }
    let honorific = matches!(
        source(chars, &atoms[head]).as_str(),
        "さん" | "くん" | "ちゃん" | "たち"
    );
    let mut first = head;
    if honorific && first > range.start {
        first -= 1;
    }
    while first > range.start {
        let previous = &atoms[first - 1];
        if source(chars, previous) == "の"
            && first >= range.start + 2
            && is_person(&atoms[first - 2], chars)
        {
            first -= 2;
        } else if matches!(previous.deprel.as_str(), "compound" | "det") {
            first -= 1;
        } else {
            break;
        }
    }
    Some(first)
}

/// Vなと closing a sentence whose speech verb came first: 彼は言った、走るなと。
fn reported_earlier(atoms: &[Atom], na: usize) -> bool {
    atoms.get(na + 1).is_some_and(|a| a.surface == "と")
        && atoms[na + 2..].iter().all(is_closing)
        && atoms[..na]
            .windows(2)
            .any(|w| matches!(w[0].surface.as_str(), "た" | "だ") && w[1].surface == "、")
        && atoms[..na].iter().any(is_speech_verb)
}

fn label(atoms: &mut Vec<Atom>, chars: &[char]) {
    let mut index = 0;
    while index < atoms.len() {
        let atom = &atoms[index];
        if atom.is_locked
            || atom.surface != "な"
            || !(ends_command(&atoms[index + 1..]) || reported_earlier(atoms, index))
        {
            index += 1;
            continue;
        }
        let Some((start, verb)) = verb_before(atoms, chars, index) else {
            index += 1;
            continue;
        };
        if is_remark(atoms, chars, start, index, &verb) {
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
        || is_person_word(&word)
}

fn is_person_word(word: &str) -> bool {
    matches!(
        word,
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
    ) || lookup_ja(word).is_some_and(|entry| entry.sem_class == Some(SemanticClass::Person))
}

/// The parts of a sentence whose prohibition is reported or has a time limit.
#[derive(Debug, Default)]
pub(super) struct Parts {
    topic: Option<Range<usize>>,
    /// Words about the speech that stand between the speaker and the listener.
    lead: Option<Range<usize>>,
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
        if let Some(lead) = &self.lead {
            out.push_str(&translate(lead.clone()));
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
    if let Some(parts) = split_inverted(atoms, chars, &text, na, tail) {
        return Some(parts);
    }
    let reported = text.get(tail).is_some_and(|w| w == "と");
    if reported {
        // Only a plain "X said (to Y)": negation, passive and further clauses
        // are not handled.
        if !plain_report(atoms, chars, tail + 1) {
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
        && let Some(first) = addressee(atoms, chars, start..ni)
    {
        parts.lead = (first > start).then_some(start..first);
        parts.addressee = Some(first..ni);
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

/// A report whose speech verb and command have changed places.
fn split_inverted(
    atoms: &[Atom],
    chars: &[char],
    text: &[String],
    na: usize,
    tail: usize,
) -> Option<Parts> {
    let is_comma = |i: usize| text.get(i).is_some_and(|w| w == "、" || w == "，");
    let speaker = |words: Range<usize>| {
        let end = words.end.checked_sub(1)?;
        matches!(text.get(end)?.as_str(), "は" | "が" | "も")
            .then_some(words.start..end)
            .filter(|who| !who.is_empty())
    };
    let verb_in = |mut words: Range<usize>| words.find(|&i| is_speech_verb(&atoms[i]));
    let parts = |topic, command| Parts {
        topic,
        command,
        reported: true,
        ..Parts::default()
    };
    // 走るな、と彼は言った。
    if is_comma(tail) && text.get(tail + 1).is_some_and(|w| w == "と") {
        let verb = verb_in(tail + 2..atoms.len())?;
        if !plain_report(atoms, chars, verb) {
            return None;
        }
        return Some(parts(speaker(tail + 2..verb), 0..na + 1));
    }
    // 彼は言った、走るなと。
    if text.get(tail).is_some_and(|w| w == "と") && atoms[tail + 1..].iter().all(is_closing) {
        let comma = (0..na).rev().find(|&i| is_comma(i))?;
        let verb = verb_in(0..comma)?;
        if !atoms[verb + 1..comma]
            .iter()
            .all(|a| matches!(source(chars, a).as_str(), "た" | "まし" | "ます" | "ました"))
        {
            return None;
        }
        return Some(parts(speaker(0..verb), comma + 1..na + 1));
    }
    None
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
        || !plain_report(atoms, chars, tail + 2)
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
        // The person before に is the listener.
        if text[open - 1] != "に" {
            return None;
        }
        let first = addressee(atoms, chars, start..open - 1)?;
        parts.lead = (first > start).then_some(start..first);
        parts.addressee = Some(first..open - 1);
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
