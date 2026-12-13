//! Direct prohibitions with a sentence-final な (`走るな` means "do not run").
//!
//! Only a verb in its dictionary form takes this な. The exclamatory or
//! confirming な (`いいな`, `行くなあ`, `雨が降るな`, `よく食べるな`) and the
//! adnominal な (`静かなところ`) keep their reading.
use std::ops::Range;

use faberline_nlp::Span;
use faberline_nlp::doc::{Document, Upos};
use faberline_nlp::lexicon::{SemanticClass, lookup_ja};

use super::{Atom, ClauseAlignment, TargetVariant, lookup_ja_lexicon_gloss};
use crate::variant::convert_zh_text_to_target_with_spans;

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
    "意外と",
    "案外",
    "確かに",
];

/// Adverbs that already carry a negative reading of their own.
const NEGATIVE_ADVERBS: &[&str] = &["二度と", "あまり", "一度も"];

// Common artifact nouns without a semantic class in the lexicon.
const ARTIFACT_TOPICS: &[&str] = &[
    "車",
    "自動車",
    "電車",
    "列車",
    "機械",
    "時計",
    "エンジン",
    "パソコン",
    "端末",
    "ロボット",
];

// These intransitive predicates describe how the artifact itself behaves.
// A transitive predicate can make a は-topic the object of a command.
const ARTIFACT_BEHAVIORS: &[&str] = &[
    "走る",
    "動く",
    "進む",
    "回る",
    "止まる",
    "鳴る",
    "揺れる",
    "走行する",
    "作動する",
    "振動する",
];

const FIRST_PERSON: &[&str] = &["私", "わたし", "僕", "俺", "わたくし"];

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

/// Verbs that can report that an instruction appears in written material.
const WRITTEN_REPORT_VERBS: &[&str] = &[
    "書く",
    "記す",
    "記載する",
    "記入する",
    "掲示する",
    "表示する",
    "載せる",
    "印刷する",
];

const WRITTEN_REPORT_SURFACES: &[&str] = &[
    "書い",
    "書かれ",
    "書き",
    "記し",
    "記載",
    "記入",
    "掲示",
    "表示",
    "載せ",
    "印刷",
];

const WRITTEN_SURFACE_NOUNS: &[&str] = &[
    "掲示板",
    "看板",
    "案内板",
    "標識",
    "注意書き",
    "黒板",
    "ホワイトボード",
    "紙",
    "紙面",
    "壁",
    "ノート",
    "メモ",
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
        "と" => rest[1..].iter().any(is_report_verb),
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

fn is_report_verb(atom: &Atom) -> bool {
    is_speech_verb(atom) || is_written_report_verb(atom)
}

fn is_written_report_verb(atom: &Atom) -> bool {
    let lemma = atom.lemma.as_deref().unwrap_or(&atom.surface);
    WRITTEN_REPORT_VERBS.contains(&lemma)
        || WRITTEN_REPORT_SURFACES.contains(&atom.surface.as_str())
}

fn written_report_action(
    atom: &Atom,
    report: Range<usize>,
    atoms: &[Atom],
    chars: &[char],
) -> Option<String> {
    let lemma = atom.lemma.as_deref().unwrap_or(&atom.surface);
    let verb = match lemma {
        "書く" | "記す" | "書い" | "書かれ" | "書き" | "記し" => "寫",
        "記載する" | "記入する" | "記載" | "記入" => "記載",
        "掲示する" | "掲示" => "張貼",
        "表示する" | "表示" => "標示",
        "載せる" | "載せ" => "刊載",
        "印刷する" | "印刷" => "印上",
        _ => return None,
    };
    let text: String = report.map(|index| source(chars, &atoms[index])).collect();
    if [
        "ません",
        "ませんでした",
        "なかった",
        "ない",
        "なかっ",
        "なく",
        "ず",
    ]
    .iter()
    .any(|negative| text.contains(negative))
    {
        if text.contains("てあり") || text.contains("てい") || text.contains("れて") {
            Some(format!("沒有{verb}著"))
        } else {
            Some(format!("沒有{verb}"))
        }
    } else if text.contains("ていました") || text.contains("ていた") {
        Some(format!("曾{verb}著"))
    } else if text.contains("ました")
        || text
            .trim_end_matches(|ch| "。．.！!…、」』".contains(ch))
            .ends_with('た')
    {
        Some(format!("{verb}了"))
    } else {
        Some(format!("{verb}著"))
    }
}

fn written_surface_prefix(
    atoms: &[Atom],
    chars: &[char],
    text: &[String],
    prefix: Range<usize>,
) -> Option<(Range<usize>, usize)> {
    for marker in prefix.start + 1..prefix.end {
        if text[marker] != "に" {
            continue;
        }
        let Some(noun_start) = (prefix.start..marker).rev().find(|&start| {
            let noun: String = atoms[start..marker]
                .iter()
                .map(|atom| source(chars, atom))
                .collect();
            WRITTEN_SURFACE_NOUNS.contains(&noun.as_str())
        }) else {
            continue;
        };
        let next = marker + 1 + usize::from(text.get(marker + 1).is_some_and(|word| word == "は"));
        return Some((noun_start..marker + 1, next));
    }
    None
}

fn touch_object_command(
    atoms: &[Atom],
    chars: &[char],
    command: Range<usize>,
    render: &mut dyn FnMut(Range<usize>) -> (String, Vec<ClauseAlignment>),
) -> Option<String> {
    let na = command
        .clone()
        .find(|&index| atoms[index].deprel == PROHIBITIVE)?;
    let (verb, lemma) = verb_before(atoms, chars, na)?;
    if !matches!(lemma.as_str(), "触る" | "触れる" | "ふれる")
        || verb <= command.start + 1
        || source(chars, &atoms[verb - 1]) != "に"
        || atoms[command.start..verb - 1]
            .iter()
            .any(|atom| atom.is_locked)
    {
        return None;
    }
    let object = render(command.start..verb - 1).0;
    if object.is_empty() {
        return None;
    }
    let surface = source(chars, &atoms[verb]);
    let action = lookup_ja_lexicon_gloss(&surface, Some(&lemma), Some(Upos::Verb))
        .unwrap_or_else(|| "觸摸".to_owned());
    Some(format!("不要{action}{object}"))
}

fn render_written_surface(
    atoms: &[Atom],
    chars: &[char],
    range: Range<usize>,
    render: &mut dyn FnMut(Range<usize>) -> (String, Vec<ClauseAlignment>),
) -> (String, Vec<ClauseAlignment>) {
    let noun_end = range.end - 1;
    let noun: String = atoms[range.start..noun_end]
        .iter()
        .map(|atom| source(chars, atom))
        .collect();
    if noun == "注意書き" {
        return ("注意事項".to_owned(), Vec::new());
    }
    if let Some(gloss) = lookup_ja_lexicon_gloss(&noun, Some(&noun), Some(Upos::Noun)) {
        (gloss, Vec::new())
    } else {
        render(range.start..noun_end)
    }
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

fn first_person_condition(prefix: &[String]) -> bool {
    let mut words = prefix.iter().rev().skip_while(|word| is_comma(word));
    words.next().is_some_and(|word| word == "なら")
        && words
            .next()
            .is_some_and(|word| word == "自分" || FIRST_PERSON.contains(&word.as_str()))
}

fn is_artifact(word: &str) -> bool {
    ARTIFACT_TOPICS.contains(&word)
        || lookup_ja(word).is_some_and(|entry| entry.sem_class == Some(SemanticClass::Artifact))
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
        || near.windows(2).any(|w| {
            matches!(
                (w[0].as_str(), w[1].as_str()),
                ("これ", "で") | ("確か", "に")
            )
        })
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
        && (near
            .windows(2)
            .any(|w| FIRST_PERSON.contains(&w[0].as_str()) && matches!(w[1].as_str(), "は" | "も"))
            || first_person_condition(&text[..clause]))
    {
        return true;
    }
    // The topic may have は or be set off by a comma. Restrict the rule to
    // intransitive behavior so a command can still target an artifact.
    if ARTIFACT_BEHAVIORS.contains(&verb)
        && (near
            .windows(2)
            .any(|w| matches!(w[1].as_str(), "は" | "も") && is_artifact(&w[0]))
            || clause >= 2 && is_comma(&text[clause - 1]) && is_artifact(&text[clause - 2]))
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
fn plain_report(atoms: &[Atom], chars: &[char], report: Range<usize>) -> bool {
    let written = if report.start < report.end {
        is_written_report_verb(&atoms[report.start])
    } else {
        false
    };
    report.start < report.end
        && is_report_verb(&atoms[report.start])
        && (written
            || !report.clone().any(|index| {
                matches!(
                    source(chars, &atoms[index]).as_str(),
                    "ない" | "なかっ" | "ませ" | "ません" | "ぬ" | "ず"
                )
            }))
        && atoms[report.start + 1..report.end].iter().all(|a| {
            let surface = source(chars, a);
            is_closing(a)
                || matches!(
                    surface.as_str(),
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
                || written
                    && matches!(
                        surface.as_str(),
                        "ませ"
                            | "ん"
                            | "ない"
                            | "なかっ"
                            | "なく"
                            | "かれ"
                            | "れ"
                            | "で"
                            | "いま"
                            | "あり"
                            | "ある"
                            | "あっ"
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
    // In names like 運転手, 手 after an activity names the person doing it.
    let practitioner = word
        .strip_suffix('手')
        .and_then(lookup_ja)
        .is_some_and(|entry| entry.upos_candidates.contains(&Upos::Verb));
    // 患者, 記者, 担当者, 店員: the last character names a person.
    let compound_person = word.chars().count() > 1
        && (word.ends_with(['者', '員']) || practitioner || is_person_word(&word));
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
    modifiers: Vec<Range<usize>>,
    written_surface: Option<Range<usize>>,
    addressee: Option<Range<usize>>,
    limit: Option<Range<usize>>,
    quoted: bool,
    /// The clause before があるまで: its condition is "there is X".
    limit_exists: bool,
    command: Range<usize>,
    report: Option<Range<usize>>,
}

impl Parts {
    pub(super) fn assemble(
        &self,
        atoms: &[Atom],
        chars: &[char],
        doc: &Document,
        sentence: usize,
        target: TargetVariant,
        render: &mut dyn FnMut(Range<usize>) -> (String, Vec<ClauseAlignment>),
    ) -> (String, Vec<ClauseAlignment>) {
        let mut text = String::new();
        let mut parts = Vec::new();
        let mut end_char = 0;
        let mut emit = |range: Range<usize>,
                        prefix: &str,
                        (body, clauses): (String, Vec<ClauseAlignment>),
                        suffix: &str| {
            let start_char = end_char;
            let prefix_chars = prefix.chars().count();
            let body_chars = body.chars().count();
            end_char += prefix_chars + body_chars + suffix.chars().count();
            text.push_str(prefix);
            text.push_str(&body);
            text.push_str(suffix);
            let source = Span {
                start_char: atoms[range.start].span.start_char,
                end_char: atoms[range.end - 1].span.end_char,
            };
            let target = Span {
                start_char,
                end_char,
            };
            if let Some(embedded) =
                embedded_alignment(source, target, body_chars, prefix_chars, clauses)
            {
                parts.extend(embedded);
            } else {
                parts.push((source, target));
            }
        };
        let limit_fragment = |range: &Range<usize>| {
            let (prefix, trim) = if self.limit_exists {
                ("有", 3)
            } else {
                ("", 1)
            };
            (prefix, range.start..range.end - trim)
        };
        if let Some(limit) = &self.limit
            && self.report.is_none()
        {
            let (prefix, fragment) = limit_fragment(limit);
            emit(limit.clone(), prefix, render(fragment), "之前");
        }
        if let Some(topic) = &self.topic {
            emit(topic.clone(), "", render(topic.clone()), "");
        }
        if let Some(surface) = &self.written_surface {
            emit(
                surface.clone(),
                "在",
                render_written_surface(atoms, chars, surface.clone(), render),
                "上",
            );
        }
        for modifier in &self.modifiers {
            let phrase = speech_modifier(atoms, chars, modifier.clone()).map_or_else(
                || render(modifier.clone()),
                |piece| (piece.to_owned(), Vec::new()),
            );
            emit(modifier.clone(), "", phrase, "");
        }
        if let Some(report) = &self.report {
            let verb = &atoms[report.start];
            let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
            let plain_say = matches!(lemma, "言う" | "いう" | "言い" | "言っ");
            let action = if plain_say {
                "說".to_owned()
            } else if let Some(action) = written_report_action(verb, report.clone(), atoms, chars) {
                action
            } else {
                lookup_ja_lexicon_gloss(&verb.surface, Some(lemma), Some(Upos::Verb))
                    .unwrap_or_else(|| source(chars, verb))
            };
            match &self.addressee {
                Some(listener)
                    if self.quoted
                        || !plain_say
                            && !matches!(action.as_str(), "警告" | "命令" | "指示" | "拜託") =>
                {
                    emit(listener.clone(), "對", render(listener.clone()), "");
                    emit(report.clone(), "", (action, Vec::new()), "");
                }
                Some(listener) => {
                    let action = if plain_say { "叫".to_owned() } else { action };
                    emit(report.clone(), "", (action, Vec::new()), "");
                    emit(listener.clone(), "", render(listener.clone()), "");
                }
                None => emit(report.clone(), "", (action, Vec::new()), ""),
            }
        }
        if let Some(limit) = &self.limit
            && self.report.is_some()
        {
            let (prefix, fragment) = limit_fragment(limit);
            emit(limit.clone(), prefix, render(fragment), "之前");
        }
        let (prefix, suffix) = if self.quoted {
            ("「", "」。")
        } else {
            ("", "。")
        };
        let command =
            if let Some(text) = touch_object_command(atoms, chars, self.command.clone(), render) {
                (text, Vec::new())
            } else {
                render(self.command.clone())
            };
        emit(self.command.clone(), prefix, command, suffix);
        if target == TargetVariant::ZhHans {
            let mut target_spans: Vec<_> = parts.iter().map(|(_, span)| *span).collect();
            text = convert_zh_text_to_target_with_spans(&text, target, &mut target_spans);
            for ((_, span), converted) in parts.iter_mut().zip(target_spans) {
                *span = converted;
            }
        }
        align(doc, sentence, text, &parts)
    }

    /// Consume a speaker ending in a topic or subject marker.
    fn take_topic(&mut self, text: &[String], prefix: Range<usize>, markers: &[&str]) -> usize {
        let Some(marker) = (prefix.start + 1..prefix.end).find(|&i| {
            markers.contains(&text[i].as_str())
                && !matches!(text[i - 1].as_str(), "で" | "に" | "まで" | "と" | "て")
        }) else {
            return prefix.start;
        };
        self.topic = Some(prefix.start..marker);
        skip_comma(text, marker + 1)
    }

    /// Consume a に recipient while leaving ordinary place and manner phrases alone.
    fn take_addressee(
        &mut self,
        atoms: &[Atom],
        chars: &[char],
        text: &[String],
        prefix: Range<usize>,
    ) -> usize {
        let Some((first, ni)) = (prefix.start + 1..prefix.end)
            .filter(|&i| text[i] == "に")
            .find_map(|ni| addressee(atoms, chars, prefix.start..ni).map(|first| (first, ni)))
        else {
            return prefix.start;
        };
        self.keep_modifier(prefix.start..first);
        self.addressee = Some(first..ni);
        ni + 1
    }

    fn keep_modifier(&mut self, range: Range<usize>) {
        if !range.is_empty() {
            self.modifiers.push(range);
        }
    }

    fn take_limit(&mut self, atoms: &[Atom], text: &[String], prefix: Range<usize>) -> usize {
        let Some(made) = limit_marker(atoms, text, prefix.clone()) else {
            return prefix.start;
        };
        self.limit_exists = made >= prefix.start + 3 && text[made - 2..made] == ["が", "ある"];
        self.limit = Some(prefix.start..made + 1);
        skip_comma(text, made + 1)
    }
}

fn limit_marker(atoms: &[Atom], text: &[String], prefix: Range<usize>) -> Option<usize> {
    (prefix.start + 1..prefix.end)
        .find(|&i| text[i] == "まで" && matches!(atoms[i - 1].upos, Some(Upos::Verb | Upos::Aux)))
}

fn speech_modifier(atoms: &[Atom], chars: &[char], range: Range<usize>) -> Option<&'static str> {
    let atoms = &atoms[range];
    if atoms.iter().any(|a| a.is_locked) {
        return None;
    }
    let phrase: String = atoms.iter().map(|a| source(chars, a)).collect();
    match phrase.as_str() {
        "大声で" | "大きな声で" => Some("大聲"),
        "小声で" | "小さな声で" => Some("小聲"),
        _ => None,
    }
}

fn is_comma(word: &str) -> bool {
    matches!(word, "、" | "，")
}

fn skip_comma(text: &[String], start: usize) -> usize {
    start + usize::from(text.get(start).is_some_and(|word| is_comma(word)))
}

/// Follow source dependency links within a nominal phrase. A relative
/// predicate can describe the nominal through another predicate.
fn modifies_nominal(phrase: &[Atom], modifier: &Atom, nominal: &Atom) -> bool {
    let Some(target) = nominal.doc_tok_idx else {
        return false;
    };
    let mut governor = modifier.head;
    for _ in 0..phrase.len() {
        let Some(index) = governor else {
            return false;
        };
        if index == target {
            return true;
        }
        governor = phrase
            .iter()
            .find(|atom| atom.doc_tok_idx == Some(index))
            .and_then(|atom| atom.head);
    }
    false
}

fn has_independent_predicate(phrase: &[Atom], nominal: &Atom) -> bool {
    phrase.iter().any(|atom| {
        (matches!(atom.upos, Some(Upos::Verb | Upos::Aux))
            || atom.upos == Some(Upos::Sconj) && atom.deprel == "mark")
            && !modifies_nominal(phrase, atom, nominal)
    })
}

/// A relative clause may describe the speaker. A time nominal that heads a
/// clause, as in 学校にいるときは, does not introduce the speaker.
fn report_topic(atoms: &[Atom], text: &[String], na: usize) -> Option<usize> {
    (1..na).find(|&marker| {
        let nominal = &atoms[marker - 1];
        text[marker] == "は"
            && (nominal.is_locked
                || matches!(nominal.upos, Some(Upos::Noun | Upos::Propn | Upos::Pron))
                    && nominal.doc_tok_idx.is_some()
                    && atoms[marker].head == nominal.doc_tok_idx)
            && !matches!(
                text[marker - 1].as_str(),
                "とき"
                    | "時"
                    | "前"
                    | "後"
                    | "あと"
                    | "間"
                    | "うち"
                    | "日"
                    | "頃"
                    | "際"
                    | "場合"
                    | "最中"
            )
            && !super::source_time_head(nominal)
            && !has_independent_predicate(&atoms[..marker - 1], nominal)
    })
}

/// The parser can attach an outer listener to a closer predicate. An
/// explicit pause or a closer nominal with the same case gives separate
/// evidence for the listener. A place marked with で or a manner adverb
/// supplies another role of the inner predicate, so it does not separate it.
fn is_inner_dative(
    atoms: &[Atom],
    chars: &[char],
    text: &[String],
    marker: usize,
    command: usize,
) -> bool {
    let Some(head) = atoms[marker - 1].head else {
        return false;
    };
    let Some(governor) = (marker + 1..command).find(|&index| {
        atoms[index].doc_tok_idx == Some(head)
            && matches!(atoms[index].upos, Some(Upos::Verb | Upos::Aux))
    }) else {
        return false;
    };
    // In the frame listener に [subject が ... V まで], the overt subject
    // starts the deadline. A に argument after that subject stays inside it.
    if limit_marker(atoms, text, governor..command)
        .is_some_and(|until| atoms[until].deprel == "case" && atoms[until].head == Some(head))
        && (marker + 2..governor).any(|ga| {
            let subject = &atoms[ga - 1];
            let modifiers = &atoms[marker + 1..ga - 1];
            text[ga] == "が"
                && atoms[ga].deprel == "case"
                && subject.doc_tok_idx.is_some()
                && atoms[ga].head == subject.doc_tok_idx
                && subject.deprel == "nsubj"
                && subject.head == Some(head)
                && modifiers
                    .iter()
                    .all(|atom| modifies_nominal(modifiers, atom, subject))
        })
    {
        return false;
    }
    // Event boundaries and weather do not take a personal recipient, even
    // when the parser attaches the nearest dative to those predicates.
    let verb = &atoms[governor];
    let lemma = verb.lemma.as_deref().unwrap_or(&verb.surface);
    if super::is_event_boundary(lemma)
        || matches!(lemma, "降る" | "止む" | "やむ" | "晴れる" | "曇る")
    {
        return false;
    }
    !text.get(marker + 1).is_some_and(|word| is_comma(word))
        && !(marker + 2..governor).any(|i| {
            let nominal = &atoms[i - 1];
            matches!(text[i].as_str(), "に" | "へ")
                && nominal.head == Some(head)
                && nominal.doc_tok_idx.is_some()
                && atoms[i].head == nominal.doc_tok_idx
                && (super::return_endpoint::is_place(nominal)
                    || addressee(atoms, chars, marker + 1..i).is_some())
        })
}

fn unquoted_addressee(
    atoms: &[Atom],
    chars: &[char],
    text: &[String],
    start: usize,
    na: usize,
) -> Option<(usize, usize)> {
    // A joined command can have a normalized lemma unlike its source text.
    let command = verb_before(atoms, chars, na).map_or(na.saturating_sub(1), |(start, _)| start);
    (start + 1..command)
        .filter(|&marker| text[marker] == "に")
        .find_map(|marker| {
            let first = addressee(atoms, chars, start..marker)?;
            let nominal = &atoms[marker - 1];
            let prefix = &atoms[start..marker - 1];
            if has_independent_predicate(prefix, nominal)
                || is_inner_dative(atoms, chars, text, marker, command)
            {
                return None;
            }
            let phrase_start = (start..first)
                .rev()
                .take_while(|&i| modifies_nominal(prefix, &atoms[i], nominal))
                .last()
                .unwrap_or(first);
            Some((phrase_start, marker))
        })
}

/// Recognize reported prohibitions and direct prohibitions with a time limit.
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
    let mut parts = Parts::default();
    if text.get(tail).is_some_and(|w| w == "と") {
        let report = tail + 1..atoms.len();
        if !plain_report(atoms, chars, report.clone()) {
            return None;
        }
        parts.report = Some(report);
    } else if !atoms[tail..].iter().all(is_closing) {
        return None;
    }

    let written = parts
        .report
        .as_ref()
        .is_some_and(|report| is_written_report_verb(&atoms[report.start]));
    let mut start = if written
        && let Some((surface, after)) = written_surface_prefix(atoms, chars, &text, 0..na)
        && surface.start == 0
        && after > surface.end
    {
        parts.written_surface = Some(surface);
        after
    } else if parts.report.is_some() {
        report_topic(atoms, &text, na).map_or(0, |marker| {
            parts.topic = Some(0..marker);
            skip_comma(&text, marker + 1)
        })
    } else {
        parts.take_topic(&text, 0..na, &["は"])
    };
    if parts.report.is_some()
        && let Some((first, marker)) = unquoted_addressee(atoms, chars, &text, start, na)
    {
        parts.keep_modifier(start..first);
        parts.addressee = Some(first..marker);
        start = marker + 1;
    }
    if written && parts.written_surface.is_none() {
        let command = verb_before(atoms, chars, na).map_or(na, |(index, _)| index);
        let touch_dative = verb_before(atoms, chars, na)
            .is_some_and(|(_, verb)| matches!(verb.as_str(), "触る" | "触れる" | "ふれる"));
        if !touch_dative
            && let Some((surface, after)) =
                written_surface_prefix(atoms, chars, &text, start..command)
        {
            parts.keep_modifier(start..surface.start);
            parts.written_surface = Some(surface);
            start = after;
        }
    }
    start = parts.take_limit(atoms, &text, start..na);
    if (parts.report.is_none() && parts.limit.is_none()) || start >= na {
        return None;
    }
    parts.command = start..tail;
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
    let verb_in = |mut words: Range<usize>| words.find(|&i| is_speech_verb(&atoms[i]));
    let (mut prefix, report, mut command_start) =
        // 走るな、と彼は言った。
        if text.get(tail).is_some_and(|w| is_comma(w))
            && text.get(tail + 1).is_some_and(|w| w == "と")
        {
            let start = tail + 2;
            let verb = verb_in(start..atoms.len())?;
            (start..verb, verb..atoms.len(), 0)
        // 彼は言った、走るなと。
        } else if text.get(tail).is_some_and(|w| w == "と")
            && atoms[tail + 1..].iter().all(is_closing)
        {
            let verb = verb_in(0..na)?;
            let comma = (verb + 1..na).find(|&i| is_comma(&text[i]))?;
            (0..verb, verb..comma, comma + 1)
        } else {
            return None;
        };
    if !plain_report(atoms, chars, report.clone()) {
        return None;
    }

    let mut parts = Parts {
        report: Some(report.clone()),
        ..Parts::default()
    };
    // A detached past date can locate a past report even when the command
    // follows the date in source order. Inside a report-first quotation,
    // the command keeps its own date.
    let time_end = if command_start == 0 { na } else { prefix.end };
    if let Some(time) = detached_past_time(atoms, text, time_end, report) {
        let next = time.end + 1;
        parts.keep_modifier(time);
        if command_start == 0 {
            command_start = next;
        } else {
            prefix.start = next;
        }
    }
    let start = parts.take_topic(text, prefix.clone(), &["は", "が", "も"]);
    let start = parts.take_addressee(atoms, chars, text, start..prefix.end);
    // A fragment that is not a known speaker or addressee is still content.
    parts.keep_modifier(start..prefix.end);
    let start = parts.take_limit(atoms, text, command_start..na);
    if start >= na {
        return None;
    }
    parts.command = start..tail;
    Some(parts)
}

fn detached_past_time(
    atoms: &[Atom],
    text: &[String],
    before: usize,
    report: Range<usize>,
) -> Option<Range<usize>> {
    if !text[report]
        .iter()
        .any(|word| matches!(word.as_str(), "た" | "だ" | "ました"))
    {
        return None;
    }
    let comma = (1..before).find(|&i| is_comma(&text[i]))?;
    if atoms[..comma].iter().any(|atom| atom.is_locked)
        || !matches!(
            text[0].as_str(),
            "昨日"
                | "きのう"
                | "一昨日"
                | "おととい"
                | "昨夜"
                | "昨晩"
                | "先日"
                | "先週"
                | "先月"
                | "去年"
                | "昨年"
                | "この前"
        )
    {
        return None;
    }
    match &text[1..comma] {
        [] => Some(0..comma),
        [part] if super::is_daypart_surface(part) => Some(0..comma),
        [particle, part] if particle == "の" && super::is_daypart_surface(part) => Some(0..comma),
        _ => None,
    }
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
        || !plain_report(atoms, chars, tail + 2..atoms.len())
    {
        return None;
    }
    let report = tail + 2..atoms.len();
    let written =
        written_report_action(&atoms[report.start], report.clone(), atoms, chars).is_some();
    if !text[open + 1..na].iter().any(|w| w == "まで") && !written {
        return None;
    }
    let mut parts = Parts {
        quoted: true,
        command: open + 1..na + 1,
        report: Some(report),
        ..Parts::default()
    };
    let mut start = 0;
    if written
        && let Some((surface, after)) = written_surface_prefix(atoms, chars, text, 0..open)
        && surface.start == 0
        && after > surface.end
    {
        parts.written_surface = Some(surface);
        start = after;
    } else if let Some(topic) = text[..open].iter().position(|w| w == "は")
        && topic > 0
    {
        parts.topic = Some(0..topic);
        start = topic + 1;
    }
    if written
        && parts.written_surface.is_none()
        && let Some((surface, after)) = written_surface_prefix(atoms, chars, text, start..open)
    {
        parts.keep_modifier(start..surface.start);
        parts.written_surface = Some(surface);
        start = after;
    }
    if start < open {
        // A person before に is the listener. A written report can also have
        // an ordinary location or subject before its quotation.
        if text[open - 1] != "に" {
            if written {
                parts.keep_modifier(start..open);
            } else {
                return None;
            }
        } else if let Some(first) = addressee(atoms, chars, start..open - 1) {
            parts.keep_modifier(start..first);
            parts.addressee = Some(first..open - 1);
        } else if written {
            parts.keep_modifier(start..open);
        } else {
            return None;
        }
    }
    Some(parts)
}

/// Keep a translated fragment's spans when they cover separate clauses.
/// The recursive translator also returns records for clauses outside the
/// fragment. Ignore those, and account for punctuation replaced by assembly.
fn embedded_alignment(
    source: Span,
    target: Span,
    fragment_chars: usize,
    prefix_chars: usize,
    clauses: Vec<ClauseAlignment>,
) -> Option<Vec<(Span, Span)>> {
    let mut spans = Vec::new();
    for clause in clauses {
        let source_start = source.start_char.max(clause.source_span.start_char);
        let source_end = source.end_char.min(clause.source_span.end_char);
        if source_start >= source_end {
            continue;
        }
        let target_start = clause.target_span.start_char;
        let target_end = clause.target_span.end_char.min(fragment_chars);
        if target_start >= target_end {
            continue;
        }
        spans.push((
            Span {
                start_char: source_start,
                end_char: source_end,
            },
            Span {
                start_char: target_start,
                end_char: target_end,
            },
        ));
    }
    spans.sort_by_key(|(_, span)| span.start_char);
    if spans.len() < 2
        || spans.first()?.1.start_char != 0
        || spans.last()?.1.end_char != fragment_chars
        || spans
            .windows(2)
            .any(|pair| pair[0].1.end_char > pair[1].1.start_char)
    {
        return None;
    }

    let fragment_start = target.start_char + prefix_chars;
    for (_, span) in &mut spans {
        span.start_char += fragment_start;
        span.end_char += fragment_start;
    }
    spans.first_mut()?.1.start_char = target.start_char;
    spans.last_mut()?.1.end_char = target.end_char;
    Some(spans)
}

fn align(
    doc: &Document,
    sentence: usize,
    text: String,
    parts: &[(Span, Span)],
) -> (String, Vec<ClauseAlignment>) {
    let alignments = doc
        .segmentation
        .clauses
        .iter()
        .enumerate()
        .filter(|(_, clause)| clause.sentence == sentence)
        .map(|(clause, source)| {
            let target_span = parts
                .iter()
                .filter(|(span, _)| {
                    span.start_char < source.span.end_char && source.span.start_char < span.end_char
                })
                .map(|(_, span)| *span)
                .reduce(|first, last| Span {
                    start_char: first.start_char.min(last.start_char),
                    end_char: first.end_char.max(last.end_char),
                })
                .unwrap_or(Span {
                    start_char: 0,
                    end_char: 0,
                });
            ClauseAlignment {
                clause,
                sentence,
                source_span: source.span,
                target_span,
            }
        })
        .collect();
    (text, alignments)
}
