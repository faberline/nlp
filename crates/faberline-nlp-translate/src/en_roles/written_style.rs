//! Use adjacent word-choice and written-domain evidence for an ambiguous style term.

use super::{RoleMode, RoleVoice, Word, nominal, predicate, tokenize_bounded, verb_lemma};

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordClass {
    Words,
    Terms,
}

impl WordClass {
    fn from(word: &Word<'_>) -> Option<Self> {
        match word.lower.as_str() {
            "words" => Some(Self::Words),
            "terms" => Some(Self::Terms),
            _ => None,
        }
    }

    fn text(self) -> &'static str {
        match self {
            Self::Words => "詞語",
            Self::Terms => "用語",
        }
    }
}

/// Render a complete four-sentence writing window. Document boundaries and
/// protected ranges are checked by the caller before it uses the result.
pub(crate) fn plan(sentences: [&str; 4]) -> Option<[String; 4]> {
    let [lead, previous, focus, following] = sentences;
    let (word_class, lead) = audience_instructions(&sentence(lead)?)?;
    let previous = replacement(&sentence(previous)?, word_class)?;
    let following = written_context(&sentence(following)?, word_class)?;
    let focus = style_statement(&sentence(focus)?)?;
    Some([lead, previous, focus, following])
}

fn sentence(source: &str) -> Option<Vec<Word<'_>>> {
    source.ends_with('.').then_some(())?;
    tokenize_bounded(source, 48)
}

fn audience_instructions(words: &[Word<'_>]) -> Option<(WordClass, String)> {
    let [
        use_word,
        article,
        same,
        noun,
        audience_part @ ..,
        do_ellipsis,
    ] = words
    else {
        return None;
    };
    if verb_lemma(&use_word.lower) != Some("use") || article.lower != "the" || same.lower != "same"
    {
        return None;
    }
    let word_class = WordClass::from(noun)?;
    let reader = nominal(audience_part)?;
    let [owner, _] = audience_part else {
        return None;
    };
    if owner.lower != "your" || do_ellipsis.lower != "does" {
        return None;
    }
    let audience = match reader.head {
        "audience" => "受眾",
        _ => return None,
    };
    Some((
        word_class,
        format!("使用和{audience}相同的{}。", word_class.text()),
    ))
}

fn replacement(words: &[Word<'_>], word_class: WordClass) -> Option<String> {
    let [replace, before, noun, with, after, ones] = words else {
        return None;
    };
    if verb_lemma(&replace.lower) != Some("replace")
        || WordClass::from(noun)? != word_class
        || with.lower != "with"
        || ones.lower != "ones"
    {
        return None;
    }
    let before = word_quality(before)?;
    let after = word_quality(after)?;
    if before == after {
        return None;
    }
    Some(format!(
        "把{before}的{}換成{after}的{}。",
        word_class.text(),
        word_class.text()
    ))
}

fn word_quality(word: &Word<'_>) -> Option<&'static str> {
    match word.lower.as_str() {
        "complex" => Some("複雜"),
        "simple" => Some("簡單"),
        _ => None,
    }
}

fn style_statement(words: &[Word<'_>]) -> Option<String> {
    let [quality, noun, copula, comparison, to, action] = words else {
        return None;
    };
    if noun.lower != "tone"
        || copula.lower != "is"
        || to.lower != "to"
        || verb_lemma(&action.lower) != Some("understand")
    {
        return None;
    }
    let manner = match quality.lower.as_str() {
        "conversational" => "口語化",
        _ => return None,
    };
    let comparison = match comparison.lower.as_str() {
        "easier" => "較容易",
        "harder" => "較難",
        _ => return None,
    };
    Some(format!("{manner}的文風{comparison}理解。"))
}

fn written_context(words: &[Word<'_>], word_class: WordClass) -> Option<String> {
    let comma = words.iter().position(|word| word.lower == ",")?;
    let [
        this,
        copula,
        emphasis,
        importance,
        with,
        written_domain @ ..,
    ] = &words[..comma]
    else {
        return None;
    };
    if this.lower != "this"
        || copula.lower != "is"
        || emphasis.lower != "especially"
        || importance.lower != "important"
        || with.lower != "with"
    {
        return None;
    }
    let domain = match written_domain {
        [site, writing] if site.lower == "web" && writing.lower == "writing" => "網頁寫作",
        _ => return None,
    };
    let [as_word, reason @ ..] = &words[comma + 1..] else {
        return None;
    };
    if as_word.lower != "as" {
        return None;
    }
    let reason = search_reason(reason, word_class)?;
    Some(format!("這對{domain}尤其重要，因為{reason}。"))
}

fn search_reason(words: &[Word<'_>], word_class: WordClass) -> Option<String> {
    let marker = words.iter().position(|word| word.lower == "that")?;
    let [quality, noun, copula, frequency, common, search, terms] = &words[..marker] else {
        return None;
    };
    if WordClass::from(noun)? != word_class
        || copula.lower != "are"
        || frequency.lower != "often"
        || common.lower != "common"
        || search.lower != "search"
        || terms.lower != "terms"
    {
        return None;
    }
    let quality = word_quality(quality)?;
    let relative = &words[marker + 1..];
    let noun = nominal(&words[marker - 2..marker])?;
    let verb = predicate(relative, 0, noun.agreement, false)?;
    if verb.lemma != "enhance"
        || verb.voice != RoleVoice::Active
        || verb.mode != RoleMode::Present
        || verb.negative
    {
        return None;
    }
    let [seo] = &relative[verb.end..] else {
        return None;
    };
    if seo.lower != "seo" {
        return None;
    }
    Some(format!(
        "{quality}的{}常被用來搜尋，有助於搜尋引擎最佳化",
        word_class.text()
    ))
}
