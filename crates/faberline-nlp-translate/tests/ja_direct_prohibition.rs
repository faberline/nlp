//! Sentence-final な after a dictionary-form verb forbids the action.
use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
    TranslationGlossary, analyze_and_translate,
};

type Term = (GlossaryKind, &'static str, &'static str);

fn run(source: &str, terms: &[Term]) -> TranslatedDocument {
    let mut glossary = TranslationGlossary::new();
    for &(kind, term, target) in terms {
        let entries = match kind {
            GlossaryKind::Actor => &mut glossary.actors,
            GlossaryKind::Object => &mut glossary.objects,
            GlossaryKind::DomainTerm => &mut glossary.domain_terms,
            GlossaryKind::Place => &mut glossary.places,
        };
        entries.push(GlossaryEntry {
            canonical: term.to_owned(),
            surfaces: vec![term.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..Default::default()
        });
    }
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    analyze_and_translate(source, &options, &glossary, None, Backend::Onnx).unwrap()
}

fn check(cases: &[(&str, &str)]) {
    for &(source, expected) in cases {
        assert_eq!(run(source, &[]).target_text, expected, "{source}");
    }
}

#[test]
fn a_direct_prohibition_keeps_its_negation() {
    check(&[
        ("走るな。", "不要跑。"),
        ("走るなよ。", "不要跑喔。"),
        ("そこへ行くな！", "不要往那裡去！"),
        ("ここで写真を撮るな。", "不要在這裡拍攝照片。"),
        ("この窓を開けるな！", "不要打開這窗戶！"),
        ("嘘をつくな。", "不要說謊。"),
        ("諦めるな。", "不要放棄。"),
        ("勉強するな。", "不要學習。"),
        ("ここでたばこを吸うな。", "不要在這裡抽菸。"),
        ("本を読むな、早く寝ろ。", "不要讀書，早點睡覺。"),
        ("先生に騙されるな。", "不要被老師欺瞞。"),
        ("山を下るな。", "不要下山。"),
        ("山を下りるな。", "不要下山。"),
        ("お金を使うな。", "不要使用金錢。"),
        ("言うな。", "不要說。"),
        ("笑うな。", "不要笑。"),
        ("死ぬな。", "不要死。"),
    ]);
}

#[test]
fn a_reported_prohibition_names_the_person_told() {
    check(&[
        ("先生は「走るな」と言いました。", "老師說「不要跑」。"),
        (
            "母は「窓を開けるな」と言いました。",
            "母親說「不要打開窗戶」。",
        ),
        ("先生は走るなと言いました。", "老師說不要跑。"),
        ("先生は学生に走るなと言いました。", "老師叫學生不要跑。"),
        (
            "母は子供に廊下で騒ぐなと言いました。",
            "母親叫孩子不要在廊下吵鬧。",
        ),
    ]);
}

#[test]
fn a_time_limit_stays_outside_the_prohibition() {
    check(&[
        ("君は暗くなるまで山を下るな。", "變得昏暗之前你不要下山。"),
        (
            "上司は部下に会議が終わるまで帰るなと言いました。",
            "會議結束之前上司叫部下不要回去。",
        ),
    ]);
}

// The gloss of 合図 belongs to the lexicon, so only the frame is fixed here.
#[test]
fn a_limit_of_something_arriving_reads_as_before_there_is_one() {
    for (source, start, end) in [
        ("合図があるまで走るな。", "有", "之前不要跑。"),
        ("合図があるまで降りるな。", "有", "之前不要下來。"),
        (
            "客室乗務員は乗客に「合図があるまで降りるな」と言いました。",
            "對乘客說「有",
            "之前不要下來」。",
        ),
    ] {
        let target = run(source, &[]).target_text;
        assert!(
            target.contains(start) && target.ends_with(end),
            "{source}: {target}"
        );
    }
}

#[test]
fn closing_particles_and_compound_verbs_still_forbid() {
    check(&[
        ("走るなよな。", "不要跑喔。"),
        ("走るなね。", "不要跑呢。"),
        ("食べすぎるな。", "不要太吃。"),
        ("お酒を飲みすぎるな。", "不要太喝酒。"),
        ("お前が言うな。", "你不要說。"),
        ("きのう学生に走るなと言った。", "きのう叫學生不要跑。"),
        (
            "先生は大きな声で学生に走るなと言った。",
            "老師大聲叫學生不要跑。",
        ),
        (
            "母は弟にゲームをするなと言っている。",
            "母親叫弟弟不要玩遊戲。",
        ),
    ]);
    assert_eq!(run("走るな！！", &[]).target_text, "不要跑");
}

/// Where 不要 cannot be placed on the right verb, nothing is added: a denied or
/// wished report, a passive one, or a quoted limit followed by another clause.
#[test]
fn a_report_that_cannot_be_placed_gets_no_negation_added() {
    for source in [
        "先生は学生に走るなと言わなかった。",
        "母は行くなと言いませんでした。",
        "彼は来るなと言いたかった。",
        "先生は走るなと言うべきだ。",
        "父に酒を飲むなと言われた。",
        "先生は「終わるまで帰るな」と言わなかった。",
        "先生は「終わるまで帰るな」と言ったが、誰も聞かなかった。",
        "「終わるまで帰るな」と先生は言った。",
        "二度と来るな。",
        "あまり飲むな。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(!target.contains("不要"), "{source}: {target}");
    }
}

#[test]
fn other_uses_of_na_do_not_forbid_anything() {
    for source in [
        "いいな。",
        "寒いな。",
        "きれいだな。",
        "行くなあ。",
        "静かなところです。",
        "読めるな。",
        "日本語が話せるな。",
        "雨が降るな。",
        "そろそろ降るな。",
        "よく食べるな。",
        "あの人はすごく走るな。",
        "彼も来るかな。",
        "音がするな。",
        "いいと思うな。",
        "大きくなるな。",
        "誰もいないな。",
        "走ったな。",
        "行きたいな。",
        "明日は行くだろうな。",
        "一緒に帰ろうな。",
        "頑張ろうな。",
        "行こうな。",
        "そうですな。",
        "困りますな。",
        "これは売れるな。",
        "この店は繁盛するな。",
        "景気は回復するな。",
        "これで安心して眠れるな。",
        "君、英語を話せるな。",
        "隣の犬がうるさく吠えるな。",
        "母は怒るな、きっと。",
        "彼はすぐ怒るな。",
        "この靴はすぐ壊れるな。",
        "この薬は効くな。",
        "今夜は冷え込むな。",
        "あの人はいつも笑うな。",
        "泣けるな。",
        "もうすぐ始まるな。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(!target.contains("不要"), "{source}: {target}");
    }
}

#[test]
fn a_prohibition_keeps_glossary_terms_and_their_spans() {
    let cases: [(&str, &[Term], &str); 3] = [
        (
            "学校で走るな。",
            &[(GlossaryKind::DomainTerm, "走る", "奔跑")],
            "不要在學校奔跑。",
        ),
        (
            "ここで写真を撮るな。",
            &[(GlossaryKind::DomainTerm, "撮る", "拍")],
            "不要在這裡拍照片。",
        ),
        (
            "先生は学生に走るなと言いました。",
            &[(GlossaryKind::Actor, "学生", "學員")],
            "老師叫學員不要跑。",
        ),
    ];
    for (source, terms, expected) in cases {
        let translated = run(source, terms);
        assert_eq!(translated.target_text, expected, "{source}");
        assert_eq!(translated.glossary_hits.len(), terms.len(), "{source}");
        for &(_, term, target) in terms {
            let hit = &translated.glossary_hits[0];
            let source_slice: String = source
                .chars()
                .skip(hit.source_span.start_char)
                .take(hit.source_span.end_char - hit.source_span.start_char)
                .collect();
            let target_slice: String = translated
                .target_text
                .chars()
                .skip(hit.target_span.start_char)
                .take(hit.target_span.end_char - hit.target_span.start_char)
                .collect();
            assert_eq!(source_slice, term);
            assert_eq!(target_slice, target);
        }
    }
}

#[test]
fn a_listener_written_as_a_compound_noun_is_still_the_one_told() {
    for listener in ["患者", "記者", "担当者", "店員"] {
        let source = format!("医者は{listener}に酒を飲むなと言いました。");
        let output = run(&source, &[]).target_text;
        assert!(
            output.contains('叫') && output.contains("不要"),
            "{source}: {output}"
        );
        assert!(!output.contains('給'), "{source}: {output}");
    }
}

#[test]
fn other_speech_verbs_and_inverted_reports_keep_the_negation() {
    for source in [
        "父は帰るなと叫びました。",
        "父は息子に帰るなと怒鳴りました。",
        "彼は走るなと命令しました。",
        "父は行くなと頼みました。",
        "先生は学生に走るなと指示しました。",
        "走るな、と彼は言った。",
        "行くな、と母は言いました。",
        "彼は言った、走るなと。",
        "「走るな」と彼は言った。",
    ] {
        let output = run(source, &[]).target_text;
        assert!(output.contains("不要"), "{source}: {output}");
    }
}

#[test]
fn a_first_person_remark_is_not_a_command_to_the_listener() {
    check(&[("私はここで待つな。", "我在這裡等待。")]);
    for source in ["僕は帰るな。", "俺はもう飲むな。"] {
        let output = run(source, &[]).target_text;
        assert!(!output.contains("不要"), "{source}: {output}");
    }
}

#[test]
fn a_prohibited_action_is_not_shown_as_ongoing() {
    let output = run("ゴミを捨てるな。", &[]).target_text;
    assert!(
        output.contains("不要") && !output.contains("正在"),
        "{output}"
    );
}
