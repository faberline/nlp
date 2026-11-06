use faberline_nlp::{Lexicon, NarrativeAnalyzer, Span, analyze, text::Locale};

fn original(text: &str, span: Span) -> String {
    text.chars()
        .skip(span.start_char)
        .take(span.end_char - span.start_char)
        .collect()
}

#[test]
fn attributes_nested_dialogue_without_looking_across_lines() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("韓立", "韓立"), ("韩立", "韓立"), ("𠮷", "𠮷")],
        ..Lexicon::default()
    };
    for (locale, quote, tag, unbound_quote) in [
        (
            Locale::ChineseTaiwan,
            "「先走。記住『等我！』」",
            "韓立說道。",
            "「別回頭！」",
        ),
        (
            Locale::ChineseChina,
            "“先走。记住‘等我！’”",
            "韩立说道。",
            "“别回头！”",
        ),
    ] {
        let analyzer = NarrativeAnalyzer::new(locale, &lexicon)?;
        let text = format!("{quote}{tag}𠮷抬手。{unbound_quote}\r\n{tag}");
        let result = analyzer.analyze(&text, "");
        let dialogue = result
            .sections
            .iter()
            .flat_map(|section| &section.units)
            .filter(|unit| unit.kind == "dialogue")
            .map(|unit| (original(&text, unit.evidence), unit.speaker.as_deref()))
            .collect::<Vec<_>>();
        assert_eq!(
            dialogue,
            [
                (quote.to_owned(), Some("韓立")),
                (unbound_quote.to_owned(), None)
            ]
        );
        let action = result
            .events
            .iter()
            .find(|event| event.actor.as_deref() == Some("𠮷"))
            .unwrap();
        let start_char = quote.chars().count() + tag.chars().count();
        assert_eq!(
            action.evidence[0],
            Span {
                start_char,
                end_char: start_char + 4,
            }
        );
        assert_eq!(original(&text, action.evidence[0]), "𠮷抬手。");
    }
    Ok(())
}

#[test]
fn keeps_speaker_tags_and_retains_text_with_crossed_quotes() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("韓立", "韓立")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for text in [
        "「先走！」韓立說道。",
        "「先走！」韓立揮手，低聲說道。",
        "（「先走！」）韓立說道。",
        "「先走！」韓立說道：「不要回頭！」",
    ] {
        let result = analyzer.analyze(text, "");
        let first_quote = result
            .sections
            .iter()
            .flat_map(|section| &section.units)
            .find(|unit| unit.kind == "dialogue")
            .unwrap();
        assert_eq!(original(text, first_quote.evidence), "「先走！」");
        assert_eq!(first_quote.speaker.as_deref(), Some("韓立"), "{text}");
    }

    let text = "「『甲」乙』韓立抬手。";
    let result = analyzer.analyze(text, "");
    assert_eq!(result.events[0].actor.as_deref(), Some("韓立"));
    assert_eq!(original(text, result.events[0].evidence[0]), text);
    Ok(())
}

#[test]
fn carries_a_pronoun_past_a_line_footer_and_ignores_the_chapter_footer() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("韓立", "韓立"), ("沈牧", "沈牧")],
        objects: &[("令牌", "令牌")],
        footers: &["<!end-chapter>"],
        line_footers: &["<LINE>"],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let text = "\u{feff}試章\r\n韓立抬手。<LINE>沈牧收起令牌。\r\n他取出令牌。<!END-CHAPTER>\r\n沈牧抬手。";
    let result = analyzer.analyze(text, "試章");
    let units = result
        .sections
        .iter()
        .flat_map(|section| &section.units)
        .map(|unit| original(text, unit.evidence))
        .collect::<Vec<_>>();
    assert_eq!(units, ["韓立抬手。", "他取出令牌。"]);
    assert_eq!(result.events.len(), 2);
    let continued = &result.events[1];
    assert_eq!(continued.actor.as_deref(), Some("韓立"));
    assert_eq!(continued.object.as_deref(), Some("令牌"));
    assert_eq!(original(text, continued.evidence[1]), "韓立");
    Ok(())
}

#[test]
fn protects_a_place_token_that_contains_an_actor_name() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("青木", "青木")],
        places: &["青木城"],
        ..Lexicon::default()
    };
    let text = "青木城出現。青木抬手。";
    let legacy = analyze(text, "", &lexicon);
    assert_eq!(legacy.events[0].actor.as_deref(), Some("青木"));

    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let result = analyzer.analyze(text, "");
    assert_eq!(result.events.len(), 2);
    assert_eq!(result.events[0].actor, None);
    assert_eq!(result.events[1].actor.as_deref(), Some("青木"));
    Ok(())
}

#[test]
fn uses_locale_sentence_breaks_in_event_analysis() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("青木", "青木"), ("沈牧", "沈牧")],
        ..Lexicon::default()
    };
    let text = "青木抬手. 沈牧出現。";
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let result = analyzer.analyze(text, "");
    let events = result
        .events
        .iter()
        .map(|event| (event.actor.as_deref(), original(text, event.evidence[0])))
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        [
            (Some("青木"), "青木抬手.".to_owned()),
            (Some("沈牧"), "沈牧出現。".to_owned()),
        ]
    );
    assert_eq!(analyze(text, "", &lexicon).events.len(), 1);
    Ok(())
}

#[test]
fn links_a_passive_action_to_the_transformed_object() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠")],
        ..Lexicon::default()
    };
    for (locale, transformation, action) in [
        (Locale::ChineseTaiwan, "一撮礦砂凝成薄片，", "隨即被取出。"),
        (Locale::ChineseChina, "一撮矿砂凝成薄片，", "随即被取出。"),
    ] {
        let source = format!("𠮷。岑棠抬手，{transformation}{action}");
        let analyzer = NarrativeAnalyzer::new(locale, &lexicon)?;
        let result = analyzer.analyze(&source, "");
        let event = result
            .events
            .iter()
            .find(|event| event.action == action)
            .unwrap();
        assert_eq!(event.actor.as_deref(), Some("岑棠"));
        assert_eq!(event.object.as_deref(), Some("薄片"));
        assert_eq!(event.status, "occurred");
        assert_eq!(original(&source, event.evidence[0]), action);
        assert_eq!(original(&source, event.evidence[1]), "岑棠");
        assert_eq!(original(&source, event.evidence[2]), transformation);
        assert_eq!(
            analyze(&source, "", &lexicon).events.last().unwrap().object,
            None
        );
    }
    Ok(())
}

#[test]
fn requires_a_linked_transformation_and_an_omitted_passive_object() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for source in [
        "岑棠抬手，一撮礦砂凝成薄片。隨即被取出。",
        "岑棠抬手，一撮礦砂凝成薄片；隨即被取出。",
        "岑棠抬手，一撮礦砂未凝成薄片，隨即被取出。",
        "岑棠抬手，一撮礦砂差點凝成薄片，隨即被取出。",
        "岑棠抬手，「一撮礦砂凝成薄片！」隨即被取出。",
        "岑棠抬手，一撮礦砂凝成薄片，陶珠被取出。",
        "岑棠抬手，一撮礦砂凝成薄片，隨即取出。",
        "岑棠抬手，一撮礦砂堆在桌上，隨即被取出。",
    ] {
        let result = analyzer.analyze(source, "");
        assert_eq!(result.events.last().unwrap().object, None, "{source}");
    }
    Ok(())
}

#[test]
fn reports_a_completed_first_person_action_with_source_evidence() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("楊苒", "楊苒"), ("杨苒", "楊苒")],
        objects: &[("救生繩", "救生繩"), ("救生绳", "救生繩")],
        ..Lexicon::default()
    };
    for (locale, quote, claim, tag, speaker) in [
        (
            Locale::ChineseTaiwan,
            "「昨夜浪太大，讓我碰巧取出了一條救生繩……」",
            "讓我碰巧取出了一條救生繩……",
            "楊苒停了一會，沒再說下去。",
            "楊苒",
        ),
        (
            Locale::ChineseChina,
            "“昨夜浪太大，让我碰巧取出了一条救生绳……”",
            "让我碰巧取出了一条救生绳……",
            "杨苒停了一会，没再说下去。",
            "杨苒",
        ),
    ] {
        let source = format!("𠮷。{quote}{tag}");
        let analyzer = NarrativeAnalyzer::new(locale, &lexicon)?;
        let result = analyzer.analyze(&source, "");
        let event = result
            .events
            .iter()
            .find(|event| event.status == "reported")
            .unwrap();
        assert_eq!(event.actor.as_deref(), Some("楊苒"));
        assert_eq!(event.object.as_deref(), Some("救生繩"));
        assert_eq!(original(&source, event.evidence[0]), claim);
        assert_eq!(original(&source, event.evidence[1]), speaker);
        assert!(
            result
                .sections
                .iter()
                .flat_map(|section| &section.units)
                .any(|unit| {
                    unit.speaker.as_deref() == Some("楊苒")
                        && original(&source, unit.evidence) == quote
                })
        );
        assert!(
            analyze(&source, "", &lexicon)
                .events
                .iter()
                .all(|event| event.status != "reported")
        );
    }
    Ok(())
}

#[test]
fn excludes_speech_without_a_directly_attributed_completed_action() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("楊苒", "楊苒"), ("寧衡", "寧衡")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for source in [
        "「我取出了救生繩。」",
        "「他取出了救生繩！」楊苒說道。",
        "「我明天要取出救生繩。」楊苒說道。",
        "「我取出了救生繩嗎？」楊苒說道。",
        "「我取出了救生繩，對嗎？」楊苒說道。",
        "「我取出過期的救生繩。」楊苒說道。",
        "「如果浪太大，我取出了救生繩。」楊苒說道。",
        "「我取出了救生繩。」楊苒聽寧衡說道。",
        "「我取出了救生繩。」\r\n楊苒說道。",
    ] {
        let result = analyzer.analyze(source, "");
        assert!(
            result.events.iter().all(|event| event.status != "reported"),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn assigns_each_quote_to_its_own_preposed_speaker() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("楊苒", "楊苒"), ("寧衡", "寧衡")],
        objects: &[("救生繩", "救生繩")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let source = "楊苒說道：「請快來幫忙」，寧衡答道：「我取出了救生繩。」";
    let result = analyzer.analyze(source, "");
    let dialogue: Vec<_> = result
        .sections
        .iter()
        .flat_map(|section| &section.units)
        .filter(|unit| unit.kind == "dialogue")
        .map(|unit| (original(source, unit.evidence), unit.speaker.as_deref()))
        .collect();
    assert_eq!(
        dialogue,
        [
            ("「請快來幫忙」".to_owned(), Some("楊苒")),
            ("「我取出了救生繩。」".to_owned(), Some("寧衡")),
        ]
    );

    let reported: Vec<_> = result
        .events
        .iter()
        .filter(|event| event.status == "reported")
        .collect();
    assert_eq!(reported.len(), 1);
    let event = reported[0];
    assert_eq!(event.actor.as_deref(), Some("寧衡"));
    assert_eq!(event.object.as_deref(), Some("救生繩"));
    let claim_start = "楊苒說道：「請快來幫忙」，寧衡答道：「".chars().count();
    let speaker_start = "楊苒說道：「請快來幫忙」，".chars().count();
    assert_eq!(
        event.evidence,
        [
            Span {
                start_char: claim_start,
                end_char: claim_start + "我取出了救生繩。".chars().count(),
            },
            Span {
                start_char: speaker_start,
                end_char: speaker_start + "寧衡".chars().count(),
            },
        ]
    );
    Ok(())
}

#[test]
fn rejects_question_dream_and_unspoken_claims() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("楊苒", "楊苒")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let reported: Vec<_> = [
        "「我取出了救生繩嗎。」楊苒說道。",
        "楊苒夢見自己說道：「我取出了救生繩。」",
        "楊苒本想開口說「我取出了救生繩。」卻忍住了。",
    ]
    .into_iter()
    .filter(|source| {
        analyzer
            .analyze(source, "")
            .events
            .iter()
            .any(|event| event.status == "reported")
    })
    .collect();
    assert!(reported.is_empty(), "{reported:?}");

    let source = "「我取出了救生繩。」楊苒說道。";
    let result = analyzer.analyze(source, "");
    let event = result
        .events
        .iter()
        .find(|event| event.status == "reported")
        .unwrap();
    assert_eq!(event.actor.as_deref(), Some("楊苒"));
    assert_eq!(original(source, event.evidence[0]), "我取出了救生繩。");
    assert_eq!(original(source, event.evidence[1]), "楊苒");
    Ok(())
}

#[test]
fn carries_the_adjacent_named_actor_after_a_detached_continuation() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠")],
        ..Lexicon::default()
    };
    for (locale, source, action) in [
        (
            Locale::ChineseTaiwan,
            "𠮷。岑棠收起羅盤。隨後，把銅板放下。",
            "把銅板放下。",
        ),
        (
            Locale::ChineseChina,
            "𠮷。岑棠收起罗盘。随后，把铜板放下。",
            "把铜板放下。",
        ),
    ] {
        let analyzer = NarrativeAnalyzer::new(locale, &lexicon)?;
        let result = analyzer.analyze(source, "");
        let continued = result.events.last().unwrap();
        assert_eq!(continued.status, "occurred");
        assert_eq!(continued.actor.as_deref(), Some("岑棠"));
        assert_eq!(original(source, continued.evidence[0]), action);
        assert_eq!(original(source, continued.evidence[1]), "岑棠");
        assert_eq!(continued.evidence[1].start_char, 2);
        assert_eq!(
            analyze(source, "", &lexicon).events.last().unwrap().actor,
            None
        );
    }
    Ok(())
}

#[test]
fn detached_continuation_stops_at_subject_and_context_boundaries() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠"), ("葉淞", "葉淞")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for (source, actor) in [
        ("岑棠收起羅盤。隨後，葉淞把銅門推開。", Some("葉淞")),
        ("岑棠收起羅盤。隨後，一名守衛把銅門推開。", None),
        ("岑棠收起羅盤。隨後，出現一名守衛。", None),
        ("岑棠收起羅盤。隨後，把銅門推開的是一名守衛。", None),
        ("岑棠收起羅盤。「請等一下！」隨後，把銅門推開。", None),
        ("岑棠收起羅盤。天色轉暗。隨後，把銅門推開。", None),
        ("岑棠收起羅盤。\n隨後，把銅門推開。", None),
        ("岑棠準備收起羅盤。隨後，把銅門推開。", None),
        ("岑棠收起羅盤。隨後，把銅門推開才能通行。", None),
        ("岑棠收起羅盤。隨後，把銅門推開才可以通行。", None),
        ("岑棠收起羅盤。隨後，把銅門推開了嗎。", None),
    ] {
        let result = analyzer.analyze(source, "");
        assert_eq!(
            result.events.last().unwrap().actor.as_deref(),
            actor,
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn disposal_frame_anchors_the_verb_after_a_lexical_patient() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("喬汐", "喬汐"), ("簡悠", "簡悠"), ("裴湛", "裴舟")],
        objects: &[("放下號", "試航機"), ("纸匣", "紙匣"), ("紙匣", "紙匣")],
        ..Lexicon::default()
    };
    for (locale, clause, actor, verb, patient, canonical) in [
        (
            Locale::ChineseTaiwan,
            "喬汐把一台放下號放下了。",
            "喬汐",
            "放下",
            "放下號",
            "試航機",
        ),
        (
            Locale::ChineseTaiwan,
            "簡悠將裴湛推開了。",
            "簡悠",
            "推開",
            "裴湛",
            "裴舟",
        ),
        (
            Locale::ChineseChina,
            "簡悠将纸匣取出了。",
            "簡悠",
            "取出",
            "纸匣",
            "紙匣",
        ),
        (
            Locale::ChineseTaiwan,
            "忽然簡悠把紙匣取出了。",
            "簡悠",
            "取出",
            "紙匣",
            "紙匣",
        ),
        (
            Locale::ChineseTaiwan,
            "簡悠已經把紙匣取出了。",
            "簡悠",
            "取出",
            "紙匣",
            "紙匣",
        ),
    ] {
        let analyzer = NarrativeAnalyzer::new(locale, &lexicon)?;
        let source = format!("𠮷。{clause}");
        let result = analyzer.analyze(&source, "");
        assert_eq!(result.events.len(), 1, "{source}");
        let event = &result.events[0];
        assert_eq!(event.status, "occurred");
        assert_eq!(event.actor.as_deref(), Some(actor));
        assert_eq!(event.object.as_deref(), Some(canonical));
        assert_eq!(
            event
                .evidence
                .iter()
                .map(|span| original(&source, *span))
                .collect::<Vec<_>>(),
            [clause, actor, verb, patient]
        );
        assert_eq!(event.evidence[0].start_char, 2);
        let verb_start = source[..source.rfind(verb).unwrap()].chars().count();
        assert_eq!(
            event.evidence[2],
            Span {
                start_char: verb_start,
                end_char: verb_start + verb.chars().count(),
            }
        );
    }
    Ok(())
}

#[test]
fn disposal_completion_does_not_require_a_named_actor() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("簡悠", "簡悠"), ("裴湛", "裴湛")],
        objects: &[("紙匣", "紙匣"), ("纸匣", "紙匣")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for (source, actor_surface, verb, patient) in [
        ("一名匠人把紙匣取出了。", "一名匠人", "取出", "紙匣"),
        ("一名守衛将裴湛推開了。", "一名守衛", "推開", "裴湛"),
    ] {
        let result = analyzer.analyze(source, "");
        let event = result.events.first().unwrap();
        assert_eq!(event.status, "occurred", "{source}");
        assert_eq!(event.actor, None, "{source}");
        assert_eq!(event.object.as_deref(), Some(patient), "{source}");
        assert_eq!(
            event
                .evidence
                .iter()
                .map(|span| original(source, *span))
                .collect::<Vec<_>>(),
            [source, actor_surface, verb, patient]
        );
    }

    for source in [
        "簡悠把紙匣取出了嗎。",
        "簡悠把紙匣取出吧。",
        "簡悠沒把紙匣取出。",
        "若簡悠把紙匣取出了。",
        "「我把紙匣取出了。」簡悠說道。",
    ] {
        let result = analyzer.analyze(source, "");
        assert!(
            result.events.iter().all(|event| event.status != "occurred"),
            "{source}"
        );
    }
    for source in [
        "簡悠抬手，一名匠人把紙匣取出了。",
        "簡悠和裴湛把紙匣取出了。",
    ] {
        let result = analyzer.analyze(source, "");
        let event = result.events.last().unwrap();
        assert_eq!(event.status, "occurred", "{source}");
        assert_eq!(event.actor, None, "{source}");
    }
    let source = "簡悠抬手，連忙把紙匣取出。";
    let (result, frames) = analyzer.analyze_with_clause_frames(source, "");
    let frame = &frames[0];
    assert_eq!(frame.actor_surface, None);
    assert_eq!(
        result.events[frame.event_index].actor.as_deref(),
        Some("簡悠")
    );
    assert_eq!(
        result.events[frame.event_index].object.as_deref(),
        Some("紙匣")
    );
    let (result, frames) = analyzer.analyze_with_clause_frames("請把紙匣取出。", "");
    assert_eq!(frames[0].actor_surface, None);
    assert_ne!(result.events[frames[0].event_index].status, "occurred");
    for source in ["簡悠将取出纸匣。", "簡悠一把取出紙匣。"] {
        let result = analyzer.analyze(source, "");
        assert!(
            result.events.iter().all(|event| event.evidence.len() == 1),
            "{source}"
        );
    }
    Ok(())
}

#[test]
fn disposal_result_requires_the_same_patient_in_the_next_clause() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("澄漪", "澄漪")],
        objects: &[("薄陶盒", "薄陶盒"), ("帆布", "帆布")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    let source = "𠮷。澄漪抬手。澄漪把薄陶盒打開了，薄陶盒裂成兩片薄屑。";
    let (result, frames) = analyzer.analyze_with_clause_frames(source, "");
    let [frame] = frames.as_slice() else {
        panic!("expected one structured clause");
    };
    assert_eq!(frame.event_index, 1);
    assert_eq!(original(source, frame.actor_surface.unwrap()), "澄漪");
    assert_eq!(original(source, frame.predicate), "打開");
    assert_eq!(original(source, frame.patient), "薄陶盒");
    assert_eq!(original(source, frame.result.unwrap()), "兩片薄屑");
    let event = &result.events[frame.event_index];
    assert_eq!(event.actor.as_deref(), Some("澄漪"));
    assert_eq!(event.object.as_deref(), Some("薄陶盒"));
    assert_eq!(original(source, event.evidence[0]), "澄漪把薄陶盒打開了，");
    assert!(event.action.contains("裂成兩片薄屑"));
    assert!(
        event
            .evidence
            .iter()
            .any(|span| original(source, *span) == "兩片薄屑")
    );

    let source = "澄漪把帆布割開成兩片。";
    let (result, frames) = analyzer.analyze_with_clause_frames(source, "");
    let frame = &frames[0];
    assert_eq!(original(source, frame.result.unwrap()), "兩片");
    assert_eq!(
        result.events[frame.event_index].object.as_deref(),
        Some("帆布")
    );

    for source in [
        "澄漪把薄陶盒打開了。薄陶盒裂成兩片薄屑。",
        "澄漪把薄陶盒打開了，旁邊的瓷扣裂成兩片薄屑。",
        "澄漪把薄陶盒打開了，薄陶盒蓋裂成兩片薄屑。",
        "澄漪把薄陶盒打開了，薄陶盒可能裂成兩片薄屑。",
        "澄漪把薄陶盒打開了，薄陶盒裂成兩片薄屑嗎？",
        "澄漪把薄陶盒打開了兩次。",
    ] {
        let result = analyzer.analyze(source, "");
        let event = result.events.first().unwrap();
        assert_eq!(event.object.as_deref(), Some("薄陶盒"), "{source}");
        assert_eq!(event.evidence.len(), 4, "{source}");
        assert!(!event.action.contains("兩片薄屑"), "{source}");
    }
    Ok(())
}

#[test]
fn disposal_frames_abstain_on_embedded_and_compound_subjects() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠"), ("葉淞", "葉淞")],
        objects: &[("紙條", "紙條")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for (text, status) in [
        ("岑棠承認葉淞把紙條撕開了。", "uncertain"),
        ("岑棠勸葉淞把紙條撕開了再離去。", "uncertain"),
        ("岑棠承認郁冉把紙條撕開了。", "uncertain"),
        ("一名守衛請陌生人把紙條撕開了。", "uncertain"),
        ("岑棠和葉淞把紙條撕開了。", "occurred"),
    ] {
        let (analysis, frames) = analyzer.analyze_with_clause_frames(text, "");
        let [frame] = frames.as_slice() else {
            panic!("expected one disposal action for {text}");
        };
        let event = &analysis.events[frame.event_index];
        assert_eq!(event.status, status, "{text}");
        assert_eq!(event.actor, None, "{text}");
        assert_eq!(frame.actor_surface, None, "{text}");
        assert_eq!(original(text, frame.predicate), "撕開");
        assert_eq!(original(text, frame.patient), "紙條");
    }
    Ok(())
}

#[test]
fn disposal_frames_keep_actors_for_modifiers_and_continuing_pronouns() -> anyhow::Result<()> {
    let lexicon = Lexicon {
        actors: &[("岑棠", "岑棠")],
        objects: &[("紙條", "紙條")],
        ..Lexicon::default()
    };
    let analyzer = NarrativeAnalyzer::new(Locale::ChineseTaiwan, &lexicon)?;
    for (text, subject) in [
        ("岑棠抬手，同樣將紙條收起后，便轉身離去。", None),
        ("岑棠抬手。\r\n然后他將紙條收起。", Some("他")),
    ] {
        let (analysis, frames) = analyzer.analyze_with_clause_frames(text, "");
        let [frame] = frames.as_slice() else {
            panic!("expected one disposal action for {text}");
        };
        let event = &analysis.events[frame.event_index];
        assert_eq!(event.status, "occurred", "{text}");
        assert_eq!(event.actor.as_deref(), Some("岑棠"), "{text}");
        assert_eq!(
            frame.actor_surface.map(|span| original(text, span)),
            subject.map(str::to_owned),
        );
        assert!(
            event
                .evidence
                .iter()
                .any(|&span| original(text, span) == "岑棠")
        );
    }
    Ok(())
}
