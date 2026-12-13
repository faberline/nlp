//! Sentence-final な after a dictionary-form verb forbids the action.
use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslatedDocument,
    TranslationGlossary, analyze_and_translate,
};

type Term = (GlossaryKind, &'static str, &'static str);

fn run(source: &str, terms: &[Term]) -> TranslatedDocument {
    run_for_variant(source, terms, TargetVariant::ZhHant)
}

fn run_for_variant(source: &str, terms: &[Term], variant: TargetVariant) -> TranslatedDocument {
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
            targets: [(variant, target.to_owned())].into(),
            ..Default::default()
        });
    }
    let options = TranslateOptions::new(variant);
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
        ("先生は学生に山を下るなと言った。", "老師叫學生不要下山。"),
        (
            "母は子供に廊下で騒ぐなと言いました。",
            "母親叫孩子不要在廊下吵鬧。",
        ),
    ]);
}

#[test]
fn a_time_limit_stays_with_the_command_it_modifies() {
    check(&[
        ("君は暗くなるまで山を下るな。", "變得昏暗之前你不要下山。"),
        (
            "上司は部下に会議が終わるまで帰るなと言いました。",
            "上司叫部下會議結束之前不要回去。",
        ),
        (
            "先生は学生に雨が止むまで外に出るなと言った。",
            "老師叫學生雨停歇之前不要給外面出去。",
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

#[test]
fn an_inverted_report_keeps_the_speaker_listener_and_manner() {
    check(&[
        ("開けるな、と先生は学生に言った。", "老師叫學生不要打開。"),
        ("触るな、と監督は大声で言った。", "監督大聲說不要觸摸。"),
        ("触るな、と監督は小声で言った。", "監督小聲說不要觸摸。"),
        ("先生は学生に言った、走るなと。", "老師叫學生不要跑。"),
        ("閉めるな、と大声で言った。", "大聲說不要關上。"),
    ]);
    let source = "開けるな、と先生は学生に言わなかった。";
    let target = run(source, &[]).target_text;
    assert!(!target.contains("不要"), "{source}: {target}");
}

#[test]
fn an_inanimate_topic_can_be_an_observation() {
    for source in [
        "新型の電車は静かに走るな。",
        "機械は静かに動くな。",
        "俺ならここに座るな。",
        "意外と早く終わるな。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(!target.contains("不要"), "{source}: {target}");
    }

    check(&[
        ("君は静かに走るな。", "你不要安靜在跑。"),
        ("この機械は使うな。", "這機械不要使用。"),
        ("その時計は捨てるな。", "那手錶不要拋棄。"),
        ("この車は動かすな。", "這輛車不要移動。"),
    ]);
}

#[test]
fn a_report_preserves_the_speech_verb_and_the_scope_of_the_deadline() {
    check(&[
        ("終わるまで立つなと言いました。", "說結束之前不要站。"),
        (
            "終わるまで学生に電話するなと言った。",
            "說結束之前不要給學生打電話。",
        ),
        ("父は扉を開けるなと怒鳴った。", "父親大吼不要打開門扇。"),
        ("父は扉を開けるなと言った。", "父親說不要打開門扇。"),
    ]);
    check(&[("係員は客に触るなと警告した。", "工作人員警告客不要觸摸。")]);
}

#[test]
fn a_role_ending_in_te_can_be_the_listener() {
    check(&[(
        "警官は運転手に車を止めるなと言いました。",
        "警官叫運轉手不要停止車。",
    )]);

    let source = "父は右手にナイフを持つなと言った。";
    let target = run(source, &[]).target_text;
    assert!(
        target.starts_with("父親說不要") && target.contains("右手"),
        "{source}: {target}"
    );
}

#[test]
fn a_prohibition_after_a_deadline_aligns_both_clauses() {
    let source = "雨が止むまで、外に出るな。";
    let doc = run(source, &[]);
    let [limit, command] = doc.clause_alignments.as_slice() else {
        panic!("{source}: {} {:?}", doc.target_text, doc.clause_alignments);
    };
    assert_eq!((limit.clause, command.clause), (0, 1));
    assert_eq!((limit.sentence, command.sentence), (0, 0));
    assert_eq!(
        (limit.source_span.start_char, limit.source_span.end_char),
        (0, 6)
    );
    assert_eq!(
        (command.source_span.start_char, command.source_span.end_char),
        (7, 13)
    );
    assert_eq!(limit.target_span.start_char, 0);
    assert!(limit.target_span.end_char <= command.target_span.start_char);
    assert_eq!(
        command.target_span.end_char,
        doc.target_text.chars().count()
    );

    let target_limit = clause_text(&doc.target_text, limit.target_span);
    let target_command = clause_text(&doc.target_text, command.target_span);
    assert!(
        target_limit.contains('雨') && target_limit.contains("之前"),
        "{target_limit}"
    );
    assert!(
        target_command.contains("不要") && target_command.contains('出'),
        "{target_command}"
    );

    let plain = run("外に出るな。", &[]);
    let [clause] = plain.clause_alignments.as_slice() else {
        panic!("{:?}", plain.clause_alignments);
    };
    assert_eq!(
        (clause.source_span.start_char, clause.source_span.end_char),
        (0, 6)
    );
    assert_eq!(clause.target_span.start_char, 0);
    assert_eq!(
        clause.target_span.end_char,
        plain.target_text.chars().count()
    );
}

#[test]
fn a_report_uses_the_requested_script() {
    let source = "先生はドアを開けるなと言いました。";
    assert_eq!(
        run_for_variant(source, &[], TargetVariant::ZhHans).target_text,
        "老师说不要打开门。"
    );
    assert_eq!(
        run_for_variant(source, &[], TargetVariant::ZhHant).target_text,
        "老師說不要打開門。"
    );
}

#[test]
fn clause_alignment_follows_the_reordered_report_and_command() {
    let source = "開けるな、と先生は学生に言った。";
    let doc = run(source, &[]);
    let [command, report] = doc.clause_alignments.as_slice() else {
        panic!("{source}: {} {:?}", doc.target_text, doc.clause_alignments);
    };
    assert_eq!((command.clause, report.clause), (0, 1));
    assert_eq!((command.sentence, report.sentence), (0, 0));
    assert_eq!(clause_text(source, command.source_span), "開けるな");
    assert_eq!(
        clause_text(source, report.source_span),
        "と先生は学生に言った。"
    );
    assert_eq!(report.target_span.start_char, 0);
    assert_eq!(report.target_span.end_char, command.target_span.start_char);
    assert_eq!(
        command.target_span.end_char,
        doc.target_text.chars().count()
    );
    assert_eq!(
        clause_text(&doc.target_text, report.target_span),
        "老師叫學生"
    );
    assert_eq!(
        clause_text(&doc.target_text, command.target_span),
        "不要打開。"
    );
}

#[test]
fn a_detached_past_time_locates_the_report_in_either_order() {
    for (source, command_index, report_text, command_text) in [
        (
            "昨日、開けるな、と先生は学生に言った。",
            1,
            "と先生は学生に言った。",
            "開けるな",
        ),
        (
            "昨日、先生は学生に言った、開けるなと。",
            2,
            "先生は学生に言った",
            "開けるなと。",
        ),
    ] {
        let doc = run(source, &[]);
        assert_eq!(doc.target_text, "老師昨天叫學生不要打開。", "{source}");
        assert_eq!(doc.clause_alignments.len(), 3, "{source}");
        for (index, clause) in doc.clause_alignments.iter().enumerate() {
            assert_eq!(clause.clause, index);
            assert_eq!(clause.sentence, 0);
        }
        let time = &doc.clause_alignments[0];
        let command = &doc.clause_alignments[command_index];
        let report = &doc.clause_alignments[3 - command_index];
        for (clause, source_text, target_text) in [
            (time, "昨日", "昨天"),
            (command, command_text, "不要打開。"),
            (report, report_text, "老師昨天叫學生"),
        ] {
            assert_eq!(clause_text(source, clause.source_span), source_text);
            assert_eq!(
                clause_text(&doc.target_text, clause.target_span),
                target_text
            );
        }
        assert!(report.target_span.start_char < time.target_span.start_char);
        assert!(time.target_span.end_char < report.target_span.end_char);
        assert_eq!(report.target_span.end_char, command.target_span.start_char);
        assert_eq!(
            command.target_span.end_char,
            doc.target_text.chars().count()
        );
    }
    check(&[
        ("昨夜、走るな、と母は言った。", "母親昨夜說不要跑。"),
        (
            "先日、開けるな、と先生は学生に警告しました。",
            "老師前幾天警告學生不要打開。",
        ),
        (
            "昨日の朝、開けるな、と先生は学生に言った。",
            "老師昨天早上叫學生不要打開。",
        ),
    ]);
}

#[test]
fn a_future_time_in_either_inverted_command_stays_inside_it() {
    for (source, time_index, command_index) in [
        ("明日、開けるな、と先生は学生に言った。", 0, 1),
        ("先生は学生に言った、明日、開けるなと。", 1, 2),
    ] {
        let doc = run(source, &[]);
        assert_eq!(doc.target_text, "老師叫學生明天，不要打開。", "{source}");
        assert_eq!(doc.clause_alignments.len(), 3, "{source}");
        let time = &doc.clause_alignments[time_index];
        let command = &doc.clause_alignments[command_index];
        let report = &doc.clause_alignments[3 - time_index - command_index];
        assert_eq!(clause_text(source, time.source_span), "明日");
        assert_eq!(clause_text(&doc.target_text, time.target_span), "明天，");
        assert_eq!(
            clause_text(&doc.target_text, command.target_span),
            "不要打開。"
        );
        assert_eq!(
            clause_text(&doc.target_text, report.target_span),
            "老師叫學生"
        );
        assert_eq!(report.target_span.end_char, time.target_span.start_char);
        assert_eq!(time.target_span.end_char, command.target_span.start_char);
    }
    check(&[(
        "夕方、雨が止むまで外に出るな、と先生は言った。",
        "老師說傍晚，雨停歇之前不要給外面出去。",
    )]);
}

#[test]
fn a_report_keeps_a_condition_and_its_recipient_inside_the_command() {
    check(&[
        (
            "先生は駅に着いたら友達に電話するなと言った。",
            "老師說如果抵達到車站，不要給朋友打電話。",
        ),
        (
            "先生は駅に着いてから友達に電話するなと言った。",
            "老師說抵達到車站後，不要給朋友打電話。",
        ),
        (
            "父は家に帰ったら友達に電話するなと言った。",
            "父親說如果回到家，不要給朋友打電話。",
        ),
        (
            "先生は学生に駅に着いたら友達に電話するなと言った。",
            "老師叫學生如果抵達到車站，不要給朋友打電話。",
        ),
    ]);
}

#[test]
fn a_noun_based_time_clause_keeps_the_command_recipient() {
    check(&[
        (
            "先生は夜になる前に友達に電話するなと言った。",
            "老師說不要在夜晚變成的前面給朋友打電話。",
        ),
        (
            "父は、家に入る前に友達に話すなと言った。",
            "父親說不要在進入家的前面給朋友說。",
        ),
        (
            "父は学校にいるときは友達に電話するなと言った。",
            "父親說在學校的時不要給朋友打電話。",
        ),
        (
            "部屋に戻った場合は友達に知らせるなと言った。",
            "說回到房間的場合不要給朋友通知。",
        ),
        (
            "先生は学生に家に着く前に友達に電話するなと言った。",
            "老師叫學生不要在抵達到家的前面給朋友打電話。",
        ),
    ]);
    for (source, start, arguments) in [
        (
            "学校にいるときは友達に電話するなと言った。",
            "說",
            &["學校", "朋友"][..],
        ),
        (
            "父は友達に会う前に学生に電話するなと言った。",
            "父親說",
            &["朋友", "學生"][..],
        ),
    ] {
        let target = run(source, &[]).target_text;
        assert!(
            target.starts_with(start) && target.contains("不要"),
            "{source}: {target}"
        );
        assert!(
            arguments.iter().all(|arg| target.contains(arg)),
            "{source}: {target}"
        );
    }
}

#[test]
fn a_relative_clause_can_describe_the_speaker() {
    check(&[
        (
            "昨日来た先生は学生に走るなと言った。",
            "昨天來的老師叫學生不要跑。",
        ),
        (
            "駅で働く駅員は乗客に立つなと言った。",
            "在車站工作的驛員叫乘客不要站。",
        ),
        (
            "駅で待つ先生は学生に走るなと言った。",
            "在車站等待老師叫學生不要跑。",
        ),
    ]);
    for (source, description, report) in [
        (
            "窓のそばに立っている先生は学生に走るなと言った。",
            "窗戶",
            "老師叫學生不要跑。",
        ),
        (
            "そこで働く先生は学生に触るなと言った。",
            "工作",
            "老師叫學生不要觸摸。",
        ),
    ] {
        let target = run(source, &[]).target_text;
        let speaker = target
            .strip_suffix(report)
            .unwrap_or_else(|| panic!("{source}: {target}"));
        assert!(speaker.contains(description), "{source}: {target}");
    }
}

#[test]
fn a_modifier_between_a_dative_and_its_predicate_does_not_change_its_role() {
    for source in [
        "父は友達に駅で会う前に学生に電話するなと言った。",
        "父は友達に初めて会う前に学生に電話するなと言った。",
        "父は友達に駅で会ってから学生に電話するなと言った。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(target.starts_with("父親說"), "{source}: {target}");
        assert!(target.contains("朋友見面"), "{source}: {target}");
        assert!(target.contains("給學生打電話"), "{source}: {target}");
        assert!(target.contains("不要"), "{source}: {target}");
    }
    check(&[
        (
            "父は兄に友達に電話するなと言った。",
            "父親叫哥哥不要給朋友打電話。",
        ),
        (
            "父は学生に、友達に駅で会う前に先輩に電話するなと言った。",
            "父親叫學生，不要在車站給朋友見面的前面給前輩打電話。",
        ),
        (
            "父は友達に学校に着いたら走るなと言った。",
            "父親叫朋友如果抵達到學校，不要跑。",
        ),
        (
            "昨日、先生は学生に言った、明日、開けるなと。",
            "老師昨天叫學生明天，不要打開。",
        ),
    ]);
}

#[test]
fn an_explicit_deadline_subject_starts_after_the_report_listener() {
    check(&[
        (
            "先生は学生に日が暮れるまで帰るなと言った。",
            "老師叫學生天結束之前不要回去。",
        ),
        (
            "母は子供に電話が来るまで家を出るなと言った。",
            "母親叫孩子電話來之前不要出去家。",
        ),
        (
            "父親は息子に先生が戻るまで教室に入るなと言った。",
            "父親叫兒子老師回來之前不要進入教室。",
        ),
        (
            "先生は生徒に地震が収まるまで窓を開けるなと言った。",
            "老師叫生徒地震平息之前不要打開窗戶。",
        ),
        (
            "彼は兄に弟が戻るまで車を動かすなと言った。",
            "他叫哥哥弟弟回來之前不要移動車。",
        ),
        (
            "父親は息子に隣の先生が戻るまで教室に入るなと言った。",
            "父親叫兒子鄰的老師回來之前不要進入教室。",
        ),
    ]);
}

#[test]
fn a_deadline_keeps_its_own_recipient_with_or_without_a_listener() {
    check(&[
        (
            "父は、先生が友達に会うまで電話するなと言った。",
            "父親說老師給朋友見面之前不要打電話。",
        ),
        (
            "父は学生に先生が友達に会うまで電話するなと言った。",
            "父親叫學生老師給朋友見面之前不要打電話。",
        ),
        (
            "父は学生に、先生が友達に会うまで電話するなと言った。",
            "父親叫學生，老師給朋友見面之前不要打電話。",
        ),
        (
            "母は子供に暗くなるまで家を出るなと言った。",
            "母親叫孩子變得昏暗之前不要出去家。",
        ),
        (
            "父は友達に駅で会うまで学生に電話するなと言った。",
            "父親說在車站給朋友見面之前不要給學生打電話。",
        ),
    ]);
}

#[test]
fn a_deadline_preserves_its_internal_clause_spans() {
    let source = "明日の朝、雨が止むまで、外に出るな。";
    let doc = run(source, &[]);
    let [time, limit, command] = doc.clause_alignments.as_slice() else {
        panic!("{source}: {} {:?}", doc.target_text, doc.clause_alignments);
    };
    assert_eq!((time.clause, limit.clause, command.clause), (0, 1, 2));
    for (clause, source_text, target_text) in [
        (time, "明日の朝", "明天早上，"),
        (limit, "雨が止むまで", "雨停歇之前"),
        (command, "外に出るな。", "不要給外面出去。"),
    ] {
        assert_eq!(clause_text(source, clause.source_span), source_text);
        assert_eq!(
            clause_text(&doc.target_text, clause.target_span),
            target_text
        );
    }
    assert_eq!(time.target_span.start_char, 0);
    assert_eq!(time.target_span.end_char, limit.target_span.start_char);
    assert_eq!(limit.target_span.end_char, command.target_span.start_char);
    assert_eq!(
        command.target_span.end_char,
        doc.target_text.chars().count()
    );
}

#[test]
fn observations_with_detached_topics_or_confirmation_stay_affirmative() {
    check(&[
        (
            "あっ、この端末、ちゃんと動くな。",
            "あっ，這端末，好好地移動。",
        ),
        (
            "確かにその新型ロボットは速く動くな。",
            "確實的那個的新型機器人快快地移動。",
        ),
        ("自分なら右へ曲がるな。", "如果自己，往右彎曲。"),
        ("俺なら、ここに座るな。", "如果我，坐到這裡。"),
        ("動くな。", "不要移動。"),
        ("君ならとにかく右へ曲がるな。", "如果你，總之不要往右彎曲。"),
    ]);
}

#[test]
fn written_prohibitions_keep_the_command_and_the_writing_report() {
    let cases = [
        (
            "掲示板には「走るな」と書いてあります。",
            "在揭示板上寫著「不要跑」。",
        ),
        (
            "掲示板に走るなと書いてあります。",
            "在揭示板上寫著不要跑。",
        ),
        ("紙に走るなと書きました。", "在紙上寫了不要跑。"),
        ("紙に走るなと書いた。", "在紙上寫了不要跑。"),
        ("紙に走るなと書く。", "在紙上寫著不要跑。"),
        (
            "紙に走るなと書いてあります。",
            "在紙上寫著不要跑。",
        ),
        (
            "担当者は学生に走るなと書いた。",
            "擔當者對學生寫了不要跑。",
        ),
        (
            "紙に「機械に触るな」と書いてあります。",
            "在紙上寫著「不要摸機械」。",
        ),
        (
            "注意書きには「走るな」と書いてあります。",
            "在注意事項上寫著「不要跑」。",
        ),
        (
            "壁には「廊下を走るな」と書かれていました。",
            "在壁上曾寫著「不要沿著廊下跑」。",
        ),
    ];
    let mut mismatches = Vec::new();
    for (source, expected) in cases {
        let actual = run(source, &[]).target_text;
        if actual != expected {
            mismatches.push(format!("{source}: expected {expected}; got {actual}"));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));

    assert_eq!(
        run_for_variant(
            "先生は学生に「机を動かすな」と書きました。",
            &[],
            TargetVariant::ZhHans
        )
        .target_text,
        "老师对学生写了“不要移动书桌”。"
    );
}

#[test]
fn a_negated_writing_report_keeps_its_outer_negation() {
    let source = "走るなと書いてありません。";
    let target = run(source, &[]).target_text;
    assert_eq!(target, "沒有寫著不要跑。", "{source}");
}

#[test]
fn ordinary_writing_of_a_prohibition_stays_inside_the_quote() {
    let source = "担当者は案内板に「出口を開けるな」と書きました。";
    let target = run(source, &[]).target_text;
    assert!(target.contains("不要打開"), "{source}: {target}");
    assert!(target.contains('「') && target.contains('」'), "{source}: {target}");
    assert!(target.find("寫了").is_some(), "{source}: {target}");
}

#[test]
fn an_unquoted_written_prohibition_keeps_its_negation_and_report() {
    for (source, report) in [
        ("触るなと書いてあります。", "寫著不要觸摸。"),
        ("壁に廊下を走るなと書かれていました。", "在壁上曾寫著不要沿著廊下跑。"),
        ("看板に触るなと書いてあります。", "寫著不要摸看板。"),
        (
            "案内板は機械を動かすなと表示しています。",
            "說明板標示著不要移動機械。",
        ),
    ] {
        let target = run(source, &[]).target_text;
        assert_eq!(target, report, "{source}");
    }
    let source = "係員は出口を開けるなと記載しました。";
    let target = run(source, &[]).target_text;
    assert!(target.contains("工作人員"), "{source}: {target}");
    assert!(target.contains("記載了"), "{source}: {target}");
    assert!(target.contains("不要打開"), "{source}: {target}");
}

#[test]
fn writing_controls_keep_outer_scope_and_literal_text() {
    let negative = run("看板に触るなと書いてありません。", &[]).target_text;
    assert_eq!(negative, "沒有寫著不要摸看板。", "{negative}");
    let quoted_negative = run("壁には「走るな」と書かれていません。", &[]).target_text;
    assert_eq!(
        quoted_negative,
        "在壁上沒有寫著「不要跑」。",
        "{quoted_negative}"
    );
    let source = "紙に「走るな」という言葉を書きませんでした。";
    let target = run(source, &[]).target_text;
    assert!(target.contains("沒有"), "{source}: {target}");
    assert!(target.contains("「不要跑」"), "{source}: {target}");

    for source in [
        "音がするなと書いてあります。",
        "紙には「走るな」という三文字が書いてあります。",
    ] {
        let target = run(source, &[]).target_text;
        assert!(!target.contains("不要"), "{source}: {target}");
    }
}

fn clause_text(text: &str, span: faberline_nlp::Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}
