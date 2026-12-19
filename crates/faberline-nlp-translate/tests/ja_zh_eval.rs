//! `ja -> zh-Hant` evaluation over `tests/data/ja_zh/challenge.tsv` with a chrF ratchet.
//!
//! See `tests/data/ja_zh/README.md` for the data format, the dev/test rule and how to
//! update `baseline.tsv`.
//!
//! Environment variables:
//! - `JA_ZH_EVAL_WRITE_BASELINE=1`: write `baseline.tsv` from this run instead of checking it.
//! - `JA_ZH_EVAL_VERBOSE=1`: print per-row details for `dev` rows (never for `test` rows).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[path = "support/ja_zh_chrf.rs"]
mod ja_zh_chrf;

use faberline_nlp::doc::model::Backend;
use faberline_nlp_translate::{
    GlossaryEntry, GlossaryKind, TargetVariant, TranslateOptions, TranslationGlossary,
    TranslationTrack, analyze_and_translate, sha256_hex,
};
use ja_zh_chrf::chrf;

/// Allowed chrF drop for keys other than overall and set/dev (points, 0-100 scale).
const CHRF_TOLERANCE: f64 = 0.5;
const HEADER: &str = "id\tset\tgenre\tphenomenon\tja\tzh_hant\tzh_hant_alt";

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ja_zh")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Split {
    Dev,
    Test,
}

#[derive(Clone)]
struct Row {
    id: String,
    set: Split,
    phenomenon: String,
    ja: String,
    refs: Vec<String>,
}

fn is_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

fn parse_challenge(text: &str) -> Result<Vec<Row>, String> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err("challenge.tsv header mismatch".to_owned());
    }
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    for (idx, line) in lines.enumerate() {
        let lineno = idx + 2;
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 6 && cols.len() != 7 {
            return Err(format!(
                "challenge.tsv line {lineno}: expected 7 columns, got {}",
                cols.len()
            ));
        }
        let set = match cols[1] {
            "dev" => Split::Dev,
            "test" => Split::Test,
            other => return Err(format!("challenge.tsv line {lineno}: bad set {other:?}")),
        };
        if !seen.insert(cols[0].to_owned()) {
            return Err(format!(
                "challenge.tsv line {lineno}: duplicate id {}",
                cols[0]
            ));
        }
        if is_blank(cols[4]) {
            return Err(format!("challenge.tsv line {lineno}: empty source"));
        }
        // An empty primary reference would make chrF score an empty output as 100.
        if is_blank(cols[5]) {
            return Err(format!(
                "challenge.tsv line {lineno}: empty primary reference"
            ));
        }
        let mut refs = vec![cols[5].to_owned()];
        if let Some(alt) = cols.get(6).filter(|s| !is_blank(s)) {
            refs.push((*alt).to_owned());
        }
        rows.push(Row {
            id: cols[0].to_owned(),
            set,
            phenomenon: cols[3].to_owned(),
            ja: cols[4].to_owned(),
            refs,
        });
    }
    Ok(rows)
}

fn has_kana(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(c,
            '\u{3041}'..='\u{3096}' // hiragana
            | '\u{30A1}'..='\u{30FA}' // katakana (without `・` and `ー`)
            | '\u{FF66}'..='\u{FF9F}' // halfwidth katakana
        )
    })
}

#[derive(Default, Clone)]
struct Agg {
    n: usize,
    chrf_sum: f64,
    exact: usize,
    kana_left: usize,
    passthrough: usize,
    errors: usize,
}

impl Agg {
    fn add(&mut self, s: &Scored) {
        self.n += 1;
        self.chrf_sum += s.chrf;
        self.exact += usize::from(s.exact);
        self.kana_left += usize::from(s.kana_left);
        self.passthrough += usize::from(s.passthrough);
        self.errors += usize::from(s.error);
    }
    fn chrf(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.chrf_sum / self.n as f64
        }
    }
    fn exact_pct(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            100.0 * self.exact as f64 / self.n as f64
        }
    }
}

struct Scored {
    chrf: f64,
    exact: bool,
    kana_left: bool,
    passthrough: bool,
    error: bool,
    output: String,
}

fn score_row(row: &Row, glossary: &TranslationGlossary) -> Scored {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let result = analyze_and_translate(&row.ja, &options, glossary, None, Backend::Onnx);
    let (output, track, error) = match result {
        Ok(doc) => (doc.target_text, Some(doc.track), false),
        Err(_) => (String::new(), None, true),
    };
    let out = output.trim();
    let chrf = row
        .refs
        .iter()
        .map(|r| chrf(out, r))
        .fold(0.0_f64, f64::max);
    Scored {
        chrf,
        exact: row.refs.iter().any(|r| r.trim() == out),
        kana_left: has_kana(out),
        passthrough: out == row.ja.trim() || track == Some(TranslationTrack::Passthrough),
        error,
        output,
    }
}

/// Ordered metric keys and their aggregates. Per-phenomenon keys cover `dev` rows only,
/// so no near-per-row `test` numbers are ever printed or stored.
fn aggregate(rows: &[Row], scored: &[Scored]) -> Vec<(String, Agg)> {
    let mut overall = Agg::default();
    let mut dev = Agg::default();
    let mut test = Agg::default();
    let mut per_ph: BTreeMap<String, Agg> = BTreeMap::new();
    for (row, s) in rows.iter().zip(scored) {
        overall.add(s);
        match row.set {
            Split::Dev => {
                dev.add(s);
                per_ph.entry(row.phenomenon.clone()).or_default().add(s);
            }
            Split::Test => test.add(s),
        }
    }
    let mut out = vec![
        ("overall".to_owned(), overall),
        ("set/dev".to_owned(), dev),
        ("set/test".to_owned(), test),
    ];
    out.extend(per_ph.into_iter().map(|(k, v)| (format!("dev/{k}"), v)));
    out
}

const CONJECTURE_TARGET: &str = "conjecture_target";
const CONJECTURE_CONTROL: &str = "conjecture_control";

fn parse_conjecture_dev(text: &str) -> Result<Vec<Row>, String> {
    if text
        .lines()
        .skip(1)
        .any(|line| !line.trim().is_empty() && line.split('\t').nth(1) != Some("dev"))
    {
        return Err("expected only dev rows".to_owned());
    }
    let rows = parse_challenge(text)?;
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    let mut sources = HashSet::new();
    for row in &rows {
        *groups.entry(&row.phenomenon).or_default() += 1;
        if !sources.insert(&row.ja) {
            return Err("duplicate Japanese source".to_owned());
        }
    }
    if groups.len() != 2
        || groups.get(CONJECTURE_TARGET) != Some(&8)
        || groups.get(CONJECTURE_CONTROL) != Some(&8)
    {
        return Err("expected 8 conjecture_target and 8 conjecture_control rows".to_owned());
    }
    Ok(rows)
}

fn conjecture_report_lines(bank: &str, rows: &[Row], scored: &[Scored]) -> Vec<String> {
    let mut lines = vec![format!(
        "report\tconjecture_dev_v1_sha256\t{}",
        sha256_hex(bank)
    )];
    lines.extend(
        aggregate(rows, scored)
            .into_iter()
            .filter(|(key, _)| key.starts_with("dev/"))
            .map(|(group, agg)| {
                format!(
                    "report\t{group}\tn={}\tchrF={:.2}\texact={}/{}",
                    agg.n,
                    agg.chrf(),
                    agg.exact,
                    agg.n
                )
            }),
    );
    lines
}

fn conjecture_sample_rows() -> Vec<Row> {
    let mut lines = vec![HEADER.to_owned()];
    for (group, prefix, count) in [(CONJECTURE_TARGET, "ct", 8), (CONJECTURE_CONTROL, "cc", 8)] {
        for i in 0..count {
            let source_id = lines.len() - 1;
            lines.push(format!(
                "{prefix}{i}\tdev\tdaily\t{group}\t日文來源{source_id}。\t繁體中文譯文{source_id}。"
            ));
        }
    }
    parse_conjecture_dev(&lines.join("\n")).unwrap()
}

#[test]
fn conjecture_dev_bank_parser_rejects_invalid_header_duplicates_and_group_sizes() {
    let valid = conjecture_sample_rows()
        .iter()
        .map(|row| {
            format!(
                "{}\tdev\tdaily\t{}\t{}\t{}",
                row.id, row.phenomenon, row.ja, row.refs[0]
            )
        })
        .collect::<Vec<_>>();
    let valid = format!("{HEADER}\n{}\n", valid.join("\n"));
    assert_eq!(parse_conjecture_dev(&valid).unwrap().len(), 16);
    assert!(parse_conjecture_dev(&valid.replacen(HEADER, "bad header", 1)).is_err());
    assert!(parse_conjecture_dev(&valid.replacen("ct1\tdev", "ct0\tdev", 1)).is_err());

    let duplicate_source = valid.replacen("日文來源1。", "日文來源0。", 1);
    assert!(
        parse_conjecture_dev(&duplicate_source)
            .err()
            .unwrap()
            .contains("duplicate Japanese source")
    );
    assert!(parse_conjecture_dev(&valid.replace("\tdev\t", "\ttest\t")).is_err());

    let fifteen = valid.lines().take(16).collect::<Vec<_>>().join("\n");
    assert!(
        parse_conjecture_dev(&fifteen)
            .err()
            .unwrap()
            .contains("8 conjecture_target and 8 conjecture_control")
    );
    let seven_nine = valid.replacen(
        "cc7\tdev\tdaily\tconjecture_control",
        "cc7\tdev\tdaily\tconjecture_target",
        1,
    );
    assert!(
        parse_conjecture_dev(&seven_nine)
            .err()
            .unwrap()
            .contains("8 conjecture_target and 8 conjecture_control")
    );
}

#[test]
fn conjecture_dev_report_groups_metrics_and_hashes_the_bank() {
    let rows = conjecture_sample_rows();
    let fake = "first-party test bank";
    let exact_chrf = chrf("same", "same");
    let different_chrf = chrf("left", "right");
    let mut scores = Vec::new();
    for row in &rows {
        let target = row.phenomenon == CONJECTURE_TARGET;
        scores.push(Scored {
            chrf: if target { exact_chrf } else { different_chrf },
            exact: target,
            kana_left: false,
            passthrough: false,
            error: false,
            output: String::new(),
        });
    }
    assert_eq!(
        conjecture_report_lines(fake, &rows, &scores),
        [
            format!("report\tconjecture_dev_v1_sha256\t{}", sha256_hex(fake)),
            format!("report\tdev/conjecture_control\tn=8\tchrF={different_chrf:.2}\texact=0/8"),
            format!("report\tdev/conjecture_target\tn=8\tchrF={exact_chrf:.2}\texact=8/8"),
        ]
    );
    let bank = format!(
        "{HEADER}\n{}\n",
        rows.iter()
            .map(|row| format!(
                "{}\tdev\tdaily\t{}\t{}\t{}",
                row.id, row.phenomenon, row.ja, row.refs[0]
            ))
            .collect::<Vec<_>>()
            .join("\n")
    );
    let with_alt = bank.replacen("\t繁體中文譯文0。", "\t繁體中文譯文0。\t替代譯文。", 1);
    assert_eq!(
        parse_conjecture_dev(&with_alt).unwrap()[0].refs,
        ["繁體中文譯文0。", "替代譯文。"]
    );
    assert_eq!(
        parse_conjecture_dev(&bank).unwrap()[0].refs,
        ["繁體中文譯文0。"]
    );
}

#[test]
fn ja_zh_hant_conjecture_dev_report() {
    let path = data_dir().join("conjecture_dev_v1.tsv");
    let bank = std::fs::read_to_string(&path).expect("read conjecture_dev_v1.tsv");
    let rows = parse_conjecture_dev(&bank).unwrap_or_else(|e| panic!("conjecture_dev_v1.tsv: {e}"));
    let glossary = TranslationGlossary::new();
    let scored: Vec<_> = rows.iter().map(|row| score_row(row, &glossary)).collect();
    for score in &scored {
        assert!(!score.error, "translation error in conjecture_dev_v1.tsv");
    }
    for line in conjecture_report_lines(&bank, &rows, &scored) {
        println!("{line}");
    }
}

/// Repo-relative path prefixes whose content decides the engine output. A baseline is
/// written only when none of them has uncommitted changes, so `engine_rev` names the exact
/// engine that produced it. Evaluation files (`tests/`) are not engine inputs.
const ENGINE_INPUTS: &[&str] = &[
    "crates/faberline-nlp-translate/src/",
    "crates/faberline-nlp/src/",
    "crates/faberline-nlp/lexicon/",
    "crates/faberline-nlp-narrative/src/",
];

/// Engine-input paths listed in `git status --porcelain=v1` output.
fn dirty_engine_inputs(porcelain: &str) -> Vec<String> {
    porcelain
        .lines()
        .filter(|l| l.len() > 3)
        .flat_map(|l| {
            let paths = &l[3..];
            // A rename lists `old -> new`; both sides matter.
            paths
                .split(" -> ")
                .map(|p| p.trim_matches('"').to_owned())
                .collect::<Vec<_>>()
        })
        .filter(|p| ENGINE_INPUTS.iter().any(|prefix| p.starts_with(prefix)))
        .collect()
}

fn git(args: &[&str]) -> Result<String, String> {
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .map_err(|e| format!("git {args:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The commit of a clean engine, or an error when the engine revision cannot be named.
fn clean_engine_revision() -> Result<String, String> {
    let root = git(&["rev-parse", "--show-toplevel"])?;
    let porcelain = std::process::Command::new("git")
        .args(["status", "--porcelain=v1", "--untracked-files=all"])
        .current_dir(root.trim())
        .output()
        .map_err(|e| format!("git status: {e}"))?;
    if !porcelain.status.success() {
        return Err("git status failed".to_owned());
    }
    let dirty = dirty_engine_inputs(&String::from_utf8_lossy(&porcelain.stdout));
    if !dirty.is_empty() {
        return Err(format!(
            "engine inputs have uncommitted changes; commit them before writing a baseline:\n{}",
            dirty.join("\n")
        ));
    }
    let rev = git(&["rev-parse", "HEAD"])?.trim().to_owned();
    if rev.is_empty() {
        return Err("git rev-parse HEAD returned nothing".to_owned());
    }
    Ok(rev)
}

fn parse_indefinite_dev(text: &str) -> Result<Vec<Row>, String> {
    if text.lines().next() != Some(HEADER) {
        return Err("indefinite_dev_v1.tsv header mismatch".to_owned());
    }
    let lines: Vec<_> = text
        .lines()
        .skip(1)
        .filter(|line| !line.trim().is_empty())
        .collect();
    if lines.iter().any(|line| line.split('\t').count() != 7) {
        return Err("indefinite_dev_v1.tsv rows must have seven columns".to_owned());
    }
    if lines
        .iter()
        .any(|line| line.split('\t').nth(1) != Some("dev"))
    {
        return Err("indefinite development bank must contain only dev rows".to_owned());
    }

    let rows = parse_challenge(text)?;
    if rows.len() != 17 {
        return Err("indefinite development bank must contain 17 rows".to_owned());
    }
    let mut sources = HashSet::new();
    if rows.iter().any(|row| !sources.insert(row.ja.as_str())) {
        return Err("indefinite development bank has duplicate source sentences".to_owned());
    }
    let targets = rows
        .iter()
        .filter(|row| row.phenomenon == "indefinite")
        .count();
    let controls = rows
        .iter()
        .filter(|row| row.phenomenon == "indefinite_control")
        .count();
    if targets != 9 || controls != 8 || targets + controls != rows.len() {
        return Err("indefinite development bank must contain 9 targets and 8 controls".to_owned());
    }
    Ok(rows)
}

#[test]
fn indefinite_dev_bank_parser_enforces_header_split_shape_and_unique_sentences() {
    let mut valid = vec![HEADER.to_owned()];
    let target_sources = [
        "何かを買った。",
        "何かを読んでいる。",
        "何かを選んでいない。",
        "何かを見つけなかった。",
        "何か新しい店ができた。",
        "何か大切な資料は残っていない。",
        "何かの理由で配送が遅れた。",
        "何かの都合で店は開かなかった。",
    ];
    let control_sources = [
        "何を買いましたか。",
        "何を読みましたか。",
        "何を選びましたか。",
        "何を見つけましたか。",
        "誰かが来ましたか。",
        "どこで資料を読みますか。",
        "まだ注文していない。",
        "昨日は誰も来なかった。",
    ];
    for i in 0..8 {
        valid.push(format!(
            "it{i}\tdev\tdaily\tindefinite\t{}\t某樣東西。\t",
            target_sources[i]
        ));
        valid.push(format!(
            "ic{i}\tdev\tdaily\tindefinite_control\t{}\t什麼？\t",
            control_sources[i]
        ));
    }
    valid.push(
        "it8\tdev\tdaily\tindefinite\t何か必要な物をまだ買っていない。\t還有某樣需要的東西沒買。\t"
            .to_owned(),
    );
    let valid = valid.join("\n");
    assert_eq!(parse_indefinite_dev(&valid).unwrap().len(), 17);
    assert!(parse_indefinite_dev(&valid.replacen(HEADER, "wrong header", 1)).is_err());
    assert!(parse_indefinite_dev(&valid.replace("\t\n", "\n")).is_err());
    assert!(parse_indefinite_dev(&valid.replace("\tdev\t", "\ttest\t")).is_err());
    let duplicate_id = format!("{valid}\n{}", valid.lines().nth(1).unwrap());
    assert!(parse_indefinite_dev(&duplicate_id).is_err());
    let duplicate_source = valid.replacen("何を読みましたか。", "何を買いましたか。", 1);
    assert!(parse_indefinite_dev(&duplicate_source).is_err());
    let fifteen = valid.lines().take(16).collect::<Vec<_>>().join("\n");
    assert!(parse_indefinite_dev(&fifteen).is_err());
    let eight_targets_nine_controls = valid.replacen("\tindefinite\t", "\tindefinite_control\t", 1);
    assert_eq!(
        eight_targets_nine_controls
            .lines()
            .skip(1)
            .filter(|line| line.split('\t').nth(3) == Some("indefinite"))
            .count(),
        8
    );
    assert_eq!(
        eight_targets_nine_controls
            .lines()
            .skip(1)
            .filter(|line| line.split('\t').nth(3) == Some("indefinite_control"))
            .count(),
        9
    );
    assert!(parse_indefinite_dev(&eight_targets_nine_controls).is_err());
    let unbalanced_groups = valid.replace("\tindefinite_control\t", "\tindefinite\t");
    assert!(parse_indefinite_dev(&unbalanced_groups).is_err());
}

#[test]
fn indefinite_scorer_accepts_an_alternate_reference() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let output = analyze_and_translate(
        "水を飲む。",
        &options,
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )
    .unwrap()
    .target_text;
    let row = Row {
        id: "score-alt".to_owned(),
        set: Split::Dev,
        phenomenon: "indefinite".to_owned(),
        ja: "水を飲む。".to_owned(),
        refs: vec![format!("{}錯", output.trim()), output.trim().to_owned()],
    };
    let result = score_row(&row, &TranslationGlossary::new());
    assert_eq!(result.chrf, 100.0);
    assert!(result.exact);
}

#[test]
fn indefinite_scorer_uses_primary_when_no_alternate_is_present() {
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let output = analyze_and_translate(
        "水を飲む。",
        &options,
        &TranslationGlossary::new(),
        None,
        Backend::Onnx,
    )
    .unwrap()
    .target_text;
    let row = Row {
        id: "score-primary".to_owned(),
        set: Split::Dev,
        phenomenon: "indefinite".to_owned(),
        ja: "水を飲む。".to_owned(),
        refs: vec![format!("{}錯", output.trim())],
    };
    let result = score_row(&row, &TranslationGlossary::new());
    assert!(result.chrf < 100.0);
    assert!(!result.exact);
}

#[test]
fn ja_zh_hant_indefinite_dev_report() {
    let path = data_dir().join("indefinite_dev_v1.tsv");
    let bank = std::fs::read_to_string(&path).expect("read indefinite_dev_v1.tsv");
    let rows = parse_indefinite_dev(&bank).unwrap_or_else(|e| panic!("indefinite_dev_v1.tsv: {e}"));

    let glossary = TranslationGlossary::new();
    let scored: Vec<_> = rows.iter().map(|row| score_row(row, &glossary)).collect();
    println!("report\tindefinite_bank_sha256\t{}", sha256_hex(&bank));
    for (key, agg) in aggregate(&rows, &scored) {
        if key.starts_with("dev/") {
            println!(
                "report\t{key}\tn={}\tchrF={:.2}\texact={}/{}",
                agg.n,
                agg.chrf(),
                agg.exact,
                agg.n,
            );
            assert_eq!(agg.errors, 0, "translation errors in {key}");
        }
    }
}

/// Phenomenon left out of the report-only dev number: with an empty glossary the engine
/// cannot transliterate names, so this group mostly measures the glossary, not the rules.
const REPORT_EXCLUDED_PHENOMENON: &str = "katakana_names";

/// Report-only lines (tab separated, starting with `report`). They are printed and written
/// into `baseline.tsv` as comments; the ratchet does not read them.
fn report_lines(rows: &[Row], scored: &[Scored]) -> Vec<String> {
    let mut dev_without = Agg::default();
    let mut dev = Agg::default();
    let mut overall = Agg::default();
    for (row, s) in rows.iter().zip(scored) {
        overall.add(s);
        if row.set == Split::Dev {
            dev.add(s);
            if row.phenomenon != REPORT_EXCLUDED_PHENOMENON {
                dev_without.add(s);
            }
        }
    }
    vec![
        format!(
            "report\tdev_without_{REPORT_EXCLUDED_PHENOMENON}\tn={}\tchrf={:.2}",
            dev_without.n,
            dev_without.chrf()
        ),
        format!("report\tkana_left_dev\t{}/{}", dev.kana_left, dev.n),
        format!(
            "report\tkana_left_overall\t{}/{}",
            overall.kana_left, overall.n
        ),
    ]
}

fn render_baseline(rev: &str, challenge_sha: &str, aggs: &[(String, Agg)]) -> String {
    let mut s = String::new();
    writeln!(
        s,
        "# ja -> zh-Hant evaluation baseline. Written by tests/ja_zh_eval.rs."
    )
    .unwrap();
    writeln!(s, "# engine_rev\t{rev}").unwrap();
    writeln!(s, "# challenge_sha256\t{challenge_sha}").unwrap();
    writeln!(s, "key\tn\tchrf\texact_pct\tkana_left\tpassthrough\terrors").unwrap();
    for (k, a) in aggs {
        writeln!(
            s,
            "{k}\t{}\t{:.2}\t{:.2}\t{}\t{}\t{}",
            a.n,
            a.chrf(),
            a.exact_pct(),
            a.kana_left,
            a.passthrough,
            a.errors
        )
        .unwrap();
    }
    s
}

struct Baseline {
    challenge_sha: String,
    chrf: BTreeMap<String, f64>,
}

/// Every aggregate key a run over `rows` produces: overall, both sets, each dev phenomenon.
fn expected_keys(rows: &[Row]) -> Vec<String> {
    let mut keys = vec![
        "overall".to_owned(),
        "set/dev".to_owned(),
        "set/test".to_owned(),
    ];
    let phenomena: std::collections::BTreeSet<&str> = rows
        .iter()
        .filter(|r| r.set == Split::Dev)
        .map(|r| r.phenomenon.as_str())
        .collect();
    keys.extend(phenomena.into_iter().map(|p| format!("dev/{p}")));
    keys
}

/// Parses `baseline.tsv` and requires exactly the `expected` keys, each once, each finite.
fn parse_baseline(text: &str, expected: &[String]) -> Result<Baseline, String> {
    let mut challenge_sha = String::new();
    let mut chrf = BTreeMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# challenge_sha256\t") {
            challenge_sha = rest.trim().to_owned();
            continue;
        }
        if line.starts_with('#') || line.starts_with("key\t") || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let value: f64 = cols
            .get(2)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("bad baseline line: {line:?}"))?;
        if !value.is_finite() {
            return Err(format!("non-finite chrF in baseline line: {line:?}"));
        }
        if chrf.insert(cols[0].to_owned(), value).is_some() {
            return Err(format!("duplicate baseline key {:?}", cols[0]));
        }
    }
    if challenge_sha.is_empty() {
        return Err("baseline has no challenge_sha256 line".to_owned());
    }
    let missing: Vec<&str> = expected
        .iter()
        .filter(|k| !chrf.contains_key(k.as_str()))
        .map(String::as_str)
        .collect();
    if !missing.is_empty() {
        return Err(format!("baseline is missing keys: {}", missing.join(", ")));
    }
    let unknown: Vec<&str> = chrf
        .keys()
        .filter(|k| !expected.contains(k))
        .map(String::as_str)
        .collect();
    if !unknown.is_empty() {
        return Err(format!("baseline has unknown keys: {}", unknown.join(", ")));
    }
    Ok(Baseline {
        challenge_sha,
        chrf,
    })
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

fn chrf_below_baseline(key: &str, now: f64, baseline: f64) -> bool {
    if !now.is_finite() {
        return true;
    }
    if matches!(key, "overall" | "set/dev") {
        // Baselines are serialized to two decimals; compare at that same precision.
        let reported_now: f64 = format!("{now:.2}")
            .parse()
            .expect("formatted finite chrF is a number");
        reported_now < baseline
    } else {
        now + CHRF_TOLERANCE < baseline
    }
}

#[test]
fn aggregate_ratchet_uses_baseline_precision_and_other_keys_keep_tolerance() {
    for key in ["overall", "set/dev"] {
        assert!(chrf_below_baseline(key, 29.47, 29.48));
        assert!(chrf_below_baseline(key, 29.38, 29.48));
        assert!(!chrf_below_baseline(key, 29.476, 29.48));
        assert!(!chrf_below_baseline(key, 29.48, 29.48));
        assert!(!chrf_below_baseline(key, 29.49, 29.48));
        assert!(chrf_below_baseline(key, f64::NAN, 29.48));
        assert!(chrf_below_baseline(key, f64::INFINITY, 29.48));
    }
    for key in ["dev/case_particles", "set/test"] {
        assert!(!chrf_below_baseline(key, 29.0, 29.5));
        assert!(chrf_below_baseline(key, 28.99, 29.5));
        assert!(chrf_below_baseline(key, f64::NAN, 29.5));
    }
}

#[test]
fn chrf_metric_sanity() {
    assert!((chrf("我去。", "我去。") - 100.0).abs() < 1e-9);
    assert_eq!(chrf("", "我去。"), 0.0);
    assert_eq!(chrf("天氣", "我去。"), 0.0);
    let partial = chrf("我去了。", "我去。");
    assert!(partial > 0.0 && partial < 100.0);
    // Recall is weighted more than precision (beta = 2).
    assert!(chrf("我去", "我去。") < chrf("我去。。", "我去。"));
}

#[test]
fn kana_detection_covers_halfwidth_katakana() {
    assert!(has_kana("東京へ"));
    assert!(has_kana("コーヒー"));
    assert!(has_kana("ｺｰﾋｰ"));
    assert!(has_kana("咖啡ｺ"));
    assert!(!has_kana("東京ー"));
    assert!(!has_kana("咖啡・紅茶"));
}

const TEST_HEADER_ROW: &str = "jz1\tdev\tdaily\tnegation\t行かない。\t不去。\t";

fn challenge_with(row: &str) -> String {
    format!("{HEADER}\n{row}\n")
}

const SHIPPING_RECIPIENT_HEADER: &str =
    "id\tset\tgenre\tphenomenon\tja\tzh_hant\tgloss_kind\tgloss_surface\tgloss_target";
const SHIPPING_RECIPIENT_GROUPS: [&str; 2] = ["shipping_recipient", "shipping_recipient_control"];

struct ShippingRecipientRow {
    row: Row,
    glossary_kind: Option<String>,
    glossary_surface: Option<String>,
    glossary_target: Option<String>,
}

fn parse_shipping_recipient_dev(text: &str) -> Result<Vec<ShippingRecipientRow>, String> {
    if text
        .lines()
        .skip(1)
        .any(|line| !line.trim().is_empty() && line.split('\t').nth(1) != Some("dev"))
    {
        return Err("expected only dev rows".to_owned());
    }
    let mut lines = text.lines();
    if lines.next() != Some(SHIPPING_RECIPIENT_HEADER) {
        return Err("shipping_recipient_dev.tsv header mismatch".to_owned());
    }
    let mut seen = HashSet::new();
    let mut groups = BTreeMap::<String, usize>::new();
    let mut rows = Vec::new();
    for (index, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let columns: Vec<_> = line.split('\t').collect();
        if columns.len() != 9 {
            return Err(format!("line {}: expected 9 columns", index + 2));
        }
        if columns[0].trim().is_empty() {
            return Err("id is required".to_owned());
        }
        if !seen.insert(columns[0].to_owned()) {
            return Err("duplicate id".to_owned());
        }
        if !SHIPPING_RECIPIENT_GROUPS.contains(&columns[3]) {
            return Err(format!("unknown group {:?}", columns[3]));
        }
        if columns[4].trim().is_empty() || columns[5].trim().is_empty() {
            return Err("source and reference are required".to_owned());
        }
        let kind = (columns[6] != "-").then(|| columns[6].to_owned());
        let surface = (columns[7] != "-").then(|| columns[7].to_owned());
        let target = (columns[8] != "-").then(|| columns[8].to_owned());
        if let Some(kind) = &kind
            && (kind.trim().is_empty() || !["actor", "place"].contains(&kind.as_str()))
        {
            return Err("glossary kind must be actor or place".to_owned());
        }
        if surface.as_deref().is_some_and(is_blank) || target.as_deref().is_some_and(is_blank) {
            return Err("glossary source and target must not be blank".to_owned());
        }
        if kind.is_some() != surface.is_some() || surface.is_some() != target.is_some() {
            return Err("incomplete glossary kind and pair".to_owned());
        }
        if let (Some(surface), Some(target)) = (&surface, &target) {
            if columns[4].matches(surface).count() != 1 {
                return Err("glossary surface must occur exactly once in source".to_owned());
            }
            if !columns[5].contains(target) {
                return Err("reference must contain glossary target".to_owned());
            }
        }
        *groups.entry(columns[3].to_owned()).or_default() += 1;
        rows.push(ShippingRecipientRow {
            row: Row {
                id: columns[0].to_owned(),
                set: Split::Dev,
                phenomenon: columns[3].to_owned(),
                ja: columns[4].to_owned(),
                refs: vec![columns[5].to_owned()],
            },
            glossary_kind: kind,
            glossary_surface: surface,
            glossary_target: target,
        });
    }
    if rows.len() != 16
        || SHIPPING_RECIPIENT_GROUPS
            .iter()
            .any(|group| groups.get(*group) != Some(&8))
    {
        return Err("expected exactly 8 rows in each shipping recipient group".to_owned());
    }
    Ok(rows)
}

#[test]
fn shipping_recipient_dev_bank_rejects_bad_splits_groups_counts_and_glossaries() {
    let focus = "recp_a01\tdev\tdaily\tshipping_recipient\t私は田中さんへ荷物を送りました。\t我把包裹寄給田中先生。\tactor\t田中さん\t田中先生";
    let control = "recp_c01\tdev\tdaily\tshipping_recipient_control\t私は田中さんに荷物を送りました。\t我把包裹寄給田中先生。\t-\t-\t-";
    let mut valid = format!("{SHIPPING_RECIPIENT_HEADER}\n");
    for index in 0..8 {
        valid.push_str(&focus.replacen("recp_a01", &format!("recp_a{index:02}"), 1));
        valid.push('\n');
        valid.push_str(&control.replacen("recp_c01", &format!("recp_c{index:02}"), 1));
        valid.push('\n');
    }
    assert_eq!(parse_shipping_recipient_dev(&valid).unwrap().len(), 16);
    let non_dev = parse_shipping_recipient_dev(&valid.replace("\tdev\t", "\ttest\t"))
        .err()
        .expect("non-dev row must be rejected");
    assert!(non_dev.contains("only dev rows"));
    let unknown_group = valid.replacen("\tshipping_recipient\t", "\tother\t", 1);
    let error = parse_shipping_recipient_dev(&unknown_group)
        .err()
        .expect("unknown group must be rejected");
    assert!(error.contains("unknown group"), "unexpected error: {error}");
    let duplicate_id = format!("{valid}{focus}\n");
    let error = parse_shipping_recipient_dev(&duplicate_id)
        .err()
        .expect("duplicate id must be rejected");
    assert!(error.contains("duplicate id"), "unexpected error: {error}");
    let missing_row = valid.replacen(&format!("{control}\n"), "", 1);
    let error = parse_shipping_recipient_dev(&missing_row)
        .err()
        .expect("missing row must be rejected");
    assert!(
        error.contains("exactly 8 rows"),
        "unexpected error: {error}"
    );
    let seven_nine = valid.replacen(
        "\tshipping_recipient\t",
        "\tshipping_recipient_control\t",
        1,
    );
    let error = parse_shipping_recipient_dev(&seven_nine)
        .err()
        .expect("uneven groups must be rejected");
    assert!(
        error.contains("exactly 8 rows"),
        "unexpected error: {error}"
    );
    let miss = focus.replace("\tactor\t田中さん\t田中先生", "\t-\t-\t田中先生");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &miss, 1)).is_err());
    let misplaced = focus.replace("\t我把包裹寄給田中先生。", "\t我把包裹寄給人物。");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &misplaced, 1)).is_err());
    let wrong_kind = focus.replace("\tactor\t田中さん", "\tthing\t田中さん");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &wrong_kind, 1)).is_err());
    let blank_id = focus.replacen("recp_a01", " ", 1);
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &blank_id, 1)).is_err());
    let blank_surface = focus.replace("\tactor\t田中さん\t田中先生", "\tactor\t \t田中先生");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &blank_surface, 1)).is_err());
    let blank_target = focus.replace("\tactor\t田中さん\t田中先生", "\tactor\t田中さん\t ");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &blank_target, 1)).is_err());
    let half_pair = focus.replace("\tactor\t田中さん\t田中先生", "\tactor\t田中さん\t-");
    assert!(parse_shipping_recipient_dev(&valid.replacen(focus, &half_pair, 1)).is_err());
}

#[test]
fn ja_zh_hant_shipping_recipient_dev_report() {
    let path = data_dir().join("shipping_recipient_dev.tsv");
    let bank = std::fs::read_to_string(&path).expect("read shipping_recipient_dev.tsv");
    let examples = parse_shipping_recipient_dev(&bank)
        .unwrap_or_else(|error| panic!("shipping_recipient_dev.tsv: {error}"));
    let rows: Vec<_> = examples.iter().map(|example| example.row.clone()).collect();
    let empty = TranslationGlossary::new();
    let mut glossary = TranslationGlossary::new();
    let mut config = String::new();
    let mut terms = BTreeMap::<&str, (&str, &str)>::new();
    for example in &examples {
        if let (Some(kind), Some(surface), Some(target)) = (
            &example.glossary_kind,
            &example.glossary_surface,
            &example.glossary_target,
        ) {
            assert!(
                terms
                    .insert(surface, (kind, target))
                    .is_none_or(|prior| prior == (kind, target)),
                "one source surface must have a consistent fixed kind and translation"
            );
        }
    }
    for (surface, (kind, target)) in terms {
        writeln!(config, "{kind}\t{surface}\t{target}").unwrap();
        let entry = GlossaryEntry {
            canonical: surface.to_owned(),
            surfaces: vec![surface.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..Default::default()
        };
        match kind {
            "actor" => glossary.actors.push(entry),
            "place" => glossary.places.push(entry),
            _ => unreachable!("the parser validates glossary kinds"),
        }
    }
    let empty_scores: Vec<_> = rows.iter().map(|row| score_row(row, &empty)).collect();
    let glossary_scores: Vec<_> = rows.iter().map(|row| score_row(row, &glossary)).collect();
    println!(
        "report\tshipping_recipient_bank_sha256\t{}",
        sha256_hex(&bank)
    );
    println!(
        "report\tshipping_recipient_glossary_sha256\t{}",
        sha256_hex(&config)
    );
    for (name, scores) in [("empty", empty_scores), ("fixed_glossary", glossary_scores)] {
        for (key, aggregate) in aggregate(&rows, &scores) {
            if key.starts_with("dev/shipping_recipient") {
                println!(
                    "report\t{name}/{key}\tn={}\tchrF={:.2}\texact={}/{}",
                    aggregate.n,
                    aggregate.chrf(),
                    aggregate.exact,
                    aggregate.n
                );
                assert_eq!(aggregate.errors, 0, "translation errors in {name}/{key}");
            }
        }
    }
    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let mut hits = 0;
    let mut unspecified_rows = 0;
    let mut unspecified_hits = 0;
    for example in examples.iter().filter(|row| row.glossary_surface.is_some()) {
        let doc = analyze_and_translate(&example.row.ja, &options, &glossary, None, Backend::Onnx)
            .expect("translation for glossary-hit report");
        let surface = example.glossary_surface.as_deref().unwrap();
        let target = example.glossary_target.as_deref().unwrap();
        let kind = match example.glossary_kind.as_deref() {
            Some("actor") => GlossaryKind::Actor,
            Some("place") => GlossaryKind::Place,
            _ => unreachable!("the parser validates glossary kinds"),
        };
        let matching: Vec<_> = doc
            .glossary_hits
            .iter()
            .filter(|hit| hit.kind == kind && hit.canonical == surface)
            .collect();
        let actor_place_hits = doc
            .glossary_hits
            .iter()
            .filter(|hit| matches!(hit.kind, GlossaryKind::Actor | GlossaryKind::Place))
            .count();
        assert_eq!(
            actor_place_hits, 1,
            "specified term row must have one total actor/place hit"
        );
        assert_eq!(
            matching.len(),
            1,
            "specified glossary term must have exactly one hit"
        );
        let hit = matching[0];
        let source: String = example
            .row
            .ja
            .chars()
            .skip(hit.source_span.start_char)
            .take(hit.source_span.end_char - hit.source_span.start_char)
            .collect();
        let output: String = doc
            .target_text
            .chars()
            .skip(hit.target_span.start_char)
            .take(hit.target_span.end_char - hit.target_span.start_char)
            .collect();
        assert_eq!(source, surface);
        assert_eq!(output, target);
        hits += 1;
    }
    for example in examples.iter().filter(|row| row.glossary_surface.is_none()) {
        unspecified_rows += 1;
        let doc = analyze_and_translate(&example.row.ja, &options, &glossary, None, Backend::Onnx)
            .expect("translation for unspecified-hit report");
        unspecified_hits += doc
            .glossary_hits
            .iter()
            .filter(|hit| matches!(hit.kind, GlossaryKind::Actor | GlossaryKind::Place))
            .count();
    }
    assert_eq!(
        hits, 8,
        "all specified terms must have one correctly spanned hit"
    );
    assert_eq!(
        unspecified_rows, 8,
        "the bank must contain eight rows without glossary terms"
    );
    assert_eq!(
        unspecified_hits, 0,
        "rows without glossary terms must not have actor/place hits"
    );
    println!(
        "report\tshipping_recipient_glossary_hits\tspecified_rows=8\tspecified_hits={hits}/8\tunspecified_rows={unspecified_rows}\tunexpected_hits={unspecified_hits}"
    );
}

#[test]
fn challenge_rejects_blank_primary_reference() {
    assert!(parse_challenge(&challenge_with(TEST_HEADER_ROW)).is_ok());
    for primary in ["", "   ", "\u{3000}"] {
        let row = format!("jz1\tdev\tdaily\tnegation\t行かない。\t{primary}\t不去。");
        let err = parse_challenge(&challenge_with(&row)).err();
        assert!(
            err.as_deref()
                .is_some_and(|e| e.contains("empty primary reference")),
            "primary {primary:?}: {err:?}"
        );
    }
    // An empty or blank alt reference is allowed and ignored.
    for alt in ["", " "] {
        let row = format!("jz1\tdev\tdaily\tnegation\t行かない。\t不去。\t{alt}");
        let rows = parse_challenge(&challenge_with(&row)).unwrap();
        assert_eq!(rows[0].refs, vec!["不去。".to_owned()]);
    }
}

fn sample_rows() -> Vec<Row> {
    let text =
        format!("{HEADER}\n{TEST_HEADER_ROW}\njz2\ttest\tdaily\tpassive\t盗まれた。\t被偷了。\t\n");
    parse_challenge(&text).unwrap()
}

#[test]
fn baseline_requires_every_key_once_and_finite() {
    let rows = sample_rows();
    let expected = expected_keys(&rows);
    assert_eq!(expected, ["overall", "set/dev", "set/test", "dev/negation"]);
    let head = "# challenge_sha256\tabc\nkey\tn\tchrf\texact_pct\tkana_left\tpassthrough\terrors\n";
    let good = format!(
        "{head}overall\t2\t10.00\t0\t0\t0\t0\nset/dev\t1\t10.00\t0\t0\t0\t0\n\
         set/test\t1\t10.00\t0\t0\t0\t0\ndev/negation\t1\t10.00\t0\t0\t0\t0\n"
    );
    assert!(parse_baseline(&good, &expected).is_ok());

    // Right hash, no rows.
    assert!(parse_baseline(head, &expected).is_err());
    // A missing key.
    let missing = good.replace("dev/negation\t1\t10.00\t0\t0\t0\t0\n", "");
    assert!(parse_baseline(&missing, &expected).is_err());
    // A duplicate key.
    let dup = format!("{good}overall\t2\t10.00\t0\t0\t0\t0\n");
    assert!(parse_baseline(&dup, &expected).is_err());
    // An unknown key.
    let unknown = format!("{good}dev/idioms\t1\t10.00\t0\t0\t0\t0\n");
    assert!(parse_baseline(&unknown, &expected).is_err());
    // Non-finite scores.
    for bad in ["NaN", "inf", "-inf"] {
        let text = good.replacen("overall\t2\t10.00", &format!("overall\t2\t{bad}"), 1);
        assert!(parse_baseline(&text, &expected).is_err(), "{bad}");
    }
    // No hash line.
    let no_hash = good.replace("# challenge_sha256\tabc\n", "");
    assert!(parse_baseline(&no_hash, &expected).is_err());
}

fn scored(chrf: f64, kana_left: bool) -> Scored {
    Scored {
        chrf,
        exact: false,
        kana_left,
        passthrough: false,
        error: false,
        output: String::new(),
    }
}

#[test]
fn report_lines_exclude_katakana_names_and_count_kana() {
    let text = format!(
        "{HEADER}\n{TEST_HEADER_ROW}\n\
         jz2\tdev\tdaily\tkatakana_names\tマリア。\t瑪麗亞。\t\n\
         jz3\ttest\tdaily\tpassive\t盗まれた。\t被偷了。\t\n"
    );
    let rows = parse_challenge(&text).unwrap();
    let s = [scored(40.0, false), scored(0.0, true), scored(10.0, true)];
    assert_eq!(
        report_lines(&rows, &s),
        [
            "report\tdev_without_katakana_names\tn=1\tchrf=40.00",
            "report\tkana_left_dev\t1/2",
            "report\tkana_left_overall\t2/3",
        ]
    );
    // Report lines are stored as comments, so the baseline parser ignores them.
    let expected = expected_keys(&rows);
    let mut baseline = render_baseline("rev", "abc", &aggregate(&rows, &s));
    for line in report_lines(&rows, &s) {
        writeln!(baseline, "# {line}").unwrap();
    }
    assert_eq!(
        parse_baseline(&baseline, &expected).unwrap().chrf.len(),
        expected.len()
    );
}

#[test]
fn dirty_engine_inputs_block_baseline_but_eval_files_do_not() {
    let porcelain = concat!(
        " M crates/faberline-nlp-translate/tests/ja_zh_eval.rs\n",
        "?? crates/faberline-nlp-translate/tests/data/ja_zh/baseline.tsv\n",
        " M README.md\n",
    );
    assert!(dirty_engine_inputs(porcelain).is_empty());
    let porcelain = concat!(
        " M crates/faberline-nlp-translate/src/lib.rs\n",
        "?? crates/faberline-nlp/lexicon/data/new.tsv\n",
        "R  crates/faberline-nlp/src/a.rs -> crates/faberline-nlp/src/b.rs\n",
        " M crates/faberline-nlp-translate/tests/ja_zh_eval.rs\n",
    );
    assert_eq!(
        dirty_engine_inputs(porcelain),
        [
            "crates/faberline-nlp-translate/src/lib.rs",
            "crates/faberline-nlp/lexicon/data/new.tsv",
            "crates/faberline-nlp/src/a.rs",
            "crates/faberline-nlp/src/b.rs",
        ]
    );
}

fn parse_direct_prohibition_dev(text: &str) -> Result<Vec<Row>, String> {
    // Check every split before parsing row contents or including any row IDs in errors.
    if text
        .lines()
        .skip(1)
        .any(|line| !line.trim().is_empty() && line.split('\t').nth(1) != Some("dev"))
    {
        return Err("expected only dev rows".to_owned());
    }
    let rows = parse_challenge(text)?;
    let groups: HashSet<_> = rows.iter().map(|row| row.phenomenon.as_str()).collect();
    if groups != HashSet::from(["direct_prohibition", "direct_prohibition_control"]) {
        return Err("expected direct_prohibition and direct_prohibition_control groups".to_owned());
    }
    Ok(rows)
}

#[test]
fn direct_prohibition_dev_bank_requires_both_groups_and_only_dev_rows() {
    let positive = "dp1\tdev\tdialogue\tdirect_prohibition\t行くな。\t不要去。";
    let control = "dp2\tdev\tdialogue\tdirect_prohibition_control\t行くかな。\t會去嗎？";
    let valid = format!("{HEADER}\n{positive}\n{control}\n");
    let rows = parse_direct_prohibition_dev(&valid).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(parse_direct_prohibition_dev(&challenge_with(positive)).is_err());
    assert!(parse_direct_prohibition_dev(&challenge_with(control)).is_err());
    assert!(parse_direct_prohibition_dev(&valid.replace("\tdev\t", "\ttest\t")).is_err());
    let unknown = "dp3\tdev\tdialogue\tother\t行こう。\t走吧。";
    assert!(parse_direct_prohibition_dev(&format!("{valid}{unknown}\n")).is_err());
}

#[test]
fn ja_zh_hant_direct_prohibition_dev_report() {
    let path = data_dir().join("direct_prohibition_dev.tsv");
    let bank = std::fs::read_to_string(path).expect("read direct_prohibition_dev.tsv");
    let rows = parse_direct_prohibition_dev(&bank)
        .unwrap_or_else(|e| panic!("direct_prohibition_dev.tsv: {e}"));
    let glossary = TranslationGlossary::new();
    let scored: Vec<_> = rows.iter().map(|row| score_row(row, &glossary)).collect();

    println!(
        "report\tdirect_prohibition_bank_sha256\t{}",
        sha256_hex(&bank)
    );
    for (key, agg) in aggregate(&rows, &scored) {
        if key.starts_with("dev/") {
            println!(
                "report\t{key}\tn={}\tchrF={:.2}\texact={}/{}",
                agg.n,
                agg.chrf(),
                agg.exact,
                agg.n,
            );
            assert_eq!(agg.errors, 0, "translation errors in {key}");
        }
    }
}

#[test]
fn ja_zh_hant_face_width_idiom_dev_report() {
    let path = data_dir().join("face_width_idiom_dev_v1.json");
    let bank = std::fs::read_to_string(&path).expect("read face_width_idiom_dev_v1.json");
    let value: serde_json::Value =
        serde_json::from_str(&bank).expect("parse face_width_idiom_dev_v1.json");
    assert_eq!(
        value.get("schema").and_then(serde_json::Value::as_str),
        Some("faberline.nlp.ja_zh.face_width_idiom_dev.v1")
    );
    assert_eq!(
        value.get("status").and_then(serde_json::Value::as_str),
        Some("development-visible")
    );
    let provenance = value.get("provenance").expect("provenance");
    assert_eq!(
        provenance
            .get("license")
            .and_then(serde_json::Value::as_str),
        Some("MIT")
    );
    assert_eq!(
        provenance
            .get("visibility")
            .and_then(serde_json::Value::as_str),
        Some("development-visible; not held out")
    );
    let items = value
        .get("items")
        .and_then(serde_json::Value::as_array)
        .expect("items array");
    assert_eq!(items.len(), 16, "unexpected development bank size");
    let mut ids = HashSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let id = item
            .get("id")
            .and_then(serde_json::Value::as_str)
            .expect("id");
        assert!(ids.insert(id), "duplicate development id");
        assert_eq!(
            item.get("set").and_then(serde_json::Value::as_str),
            Some("dev"),
            "development bank contains a non-dev item"
        );
        assert_eq!(
            item.get("visibility").and_then(serde_json::Value::as_str),
            Some("development-visible"),
            "development bank item is not visible"
        );
        assert_eq!(
            item.get("heldout").and_then(serde_json::Value::as_bool),
            Some(false),
            "development bank item is held out"
        );
        let phenomenon = item
            .get("phenomenon")
            .and_then(serde_json::Value::as_str)
            .expect("phenomenon");
        *counts.entry(phenomenon.to_owned()).or_default() += 1;
        let ja = item
            .get("jp")
            .and_then(serde_json::Value::as_str)
            .expect("jp");
        let zh = item
            .get("zh_hant")
            .and_then(serde_json::Value::as_str)
            .expect("zh_hant");
        let mut refs = vec![zh.to_owned()];
        if let Some(alt) = item
            .get("zh_hant_alt")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !is_blank(s))
        {
            refs.push(alt.to_owned());
        }
        rows.push(Row {
            id: id.to_owned(),
            set: Split::Dev,
            phenomenon: phenomenon.to_owned(),
            ja: ja.to_owned(),
            refs,
        });
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            ("face_wide_idiom".to_owned(), 8),
            ("literal_face_width".to_owned(), 4),
            ("face_without_idiom_control".to_owned(), 4),
        ]),
        "unexpected development phenomena"
    );

    let glossary = TranslationGlossary::new();
    let scored: Vec<_> = rows.iter().map(|row| score_row(row, &glossary)).collect();
    println!(
        "report\tface_width_idiom_bank_sha256\t{}",
        sha256_hex(&bank)
    );
    for (key, agg) in aggregate(&rows, &scored) {
        if key.starts_with("dev/") {
            println!(
                "report\t{key}\tn={}\tchrF={:.2}\texact={}/{}",
                agg.n,
                agg.chrf(),
                agg.exact,
                agg.n,
            );
            assert_eq!(agg.errors, 0, "translation errors in {key}");
        }
    }
}

#[test]
fn ja_zh_hant_consult_relative_dev_report() {
    use faberline_nlp_translate::GlossaryEntry;

    fn field<'a>(value: &'a serde_json::Value, key: &str) -> &'a str {
        value
            .get(key)
            .and_then(serde_json::Value::as_str)
            .expect(key)
    }

    let bank = std::fs::read_to_string(data_dir().join("consult_relative_dev_v1.json"))
        .expect("read consult_relative_dev_v1.json");
    let value: serde_json::Value = serde_json::from_str(&bank).expect("parse consult bank");
    assert_eq!(
        field(&value, "schema"),
        "faberline.nlp.ja_zh.consult_relative_dev.v1"
    );
    assert_eq!(field(&value, "status"), "development-visible");
    assert_eq!(field(&value["provenance"], "license"), "MIT");
    let items = value["items"].as_array().expect("items");
    assert_eq!(items.len(), 22);
    let mut ids = HashSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut rows = Vec::with_capacity(items.len());
    let mut scored = Vec::with_capacity(items.len());
    for item in items {
        assert_eq!(field(item, "set"), "dev");
        assert_eq!(field(item, "visibility"), "development-visible");
        assert_eq!(item["heldout"].as_bool(), Some(false));
        let id = field(item, "id");
        assert!(ids.insert(id), "duplicate development id");
        let group = field(item, "group");
        *counts.entry(group.to_owned()).or_default() += 1;
        let mut refs = vec![field(item, "zh_hant").to_owned()];
        if let Some(alt) = item.get("zh_hant_alt").and_then(serde_json::Value::as_str) {
            assert!(!is_blank(alt));
            refs.push(alt.to_owned());
        }
        let row = Row {
            id: id.to_owned(),
            set: Split::Dev,
            phenomenon: group.to_owned(),
            ja: field(item, "jp").to_owned(),
            refs,
        };
        assert!(!is_blank(&row.ja) && !is_blank(&row.refs[0]));
        let mut glossary = TranslationGlossary::new();
        if let Some(profile) = item.get("profile").and_then(serde_json::Value::as_str) {
            assert!(matches!(profile, "consult_term" | "partner_term"));
            let term = &value["glossary_profiles"][profile];
            let source = field(term, "source");
            glossary.domain_terms.push(GlossaryEntry {
                canonical: source.to_owned(),
                surfaces: vec![source.to_owned()],
                targets: [(TargetVariant::ZhHant, field(term, "target").to_owned())].into(),
                ..GlossaryEntry::default()
            });
        }
        scored.push(score_row(&row, &glossary));
        rows.push(row);
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            ("consult_person".to_owned(), 6),
            ("consult_polarity_time".to_owned(), 4),
            ("consult_roles".to_owned(), 3),
            ("contrast_control".to_owned(), 5),
            ("literal_quote".to_owned(), 2),
            ("glossary_control".to_owned(), 2),
        ])
    );
    println!(
        "report\tconsult_relative_bank_sha256\t{}",
        sha256_hex(&bank)
    );
    for (key, agg) in aggregate(&rows, &scored) {
        if key.starts_with("dev/") {
            println!(
                "report\t{key}\tn={}\tchrF={:.2}\texact={}/{}",
                agg.n,
                agg.chrf(),
                agg.exact,
                agg.n,
            );
            assert_eq!(agg.errors, 0, "translation errors in {key}");
        }
    }
}

#[test]
fn ja_zh_hant_challenge_ratchet() {
    let dir = data_dir();
    let challenge = std::fs::read_to_string(dir.join("challenge.tsv")).expect("read challenge.tsv");
    let challenge_sha = sha256_hex(&challenge);
    let rows = parse_challenge(&challenge).unwrap_or_else(|e| panic!("{e}"));
    let glossary = TranslationGlossary::new();
    let verbose = env_flag("JA_ZH_EVAL_VERBOSE");

    let scored: Vec<Scored> = rows.iter().map(|r| score_row(r, &glossary)).collect();

    if verbose {
        for (row, s) in rows.iter().zip(&scored) {
            // Never print test sentences, outputs or per-row scores.
            if row.set == Split::Dev {
                println!(
                    "{}\t{}\tchrF={:.1}{}{}\t{} => {}",
                    row.id,
                    row.phenomenon,
                    s.chrf,
                    if s.kana_left { " kana" } else { "" },
                    if s.passthrough { " passthrough" } else { "" },
                    row.ja,
                    s.output.trim()
                );
            }
        }
    }

    let aggs = aggregate(&rows, &scored);
    println!("key\tn\tchrF\texact%\tkana_left\tpassthrough\terrors");
    for (k, a) in &aggs {
        println!(
            "{k}\t{}\t{:.2}\t{:.1}\t{}\t{}\t{}",
            a.n,
            a.chrf(),
            a.exact_pct(),
            a.kana_left,
            a.passthrough,
            a.errors
        );
    }

    // Report-only numbers: printed and stored as comments, never part of the ratchet.
    let report = report_lines(&rows, &scored);
    for line in &report {
        println!("{line}");
    }

    let baseline_path = dir.join("baseline.tsv");
    if env_flag("JA_ZH_EVAL_WRITE_BASELINE") {
        let rev = clean_engine_revision().unwrap_or_else(|e| panic!("{e}"));
        let mut text = render_baseline(&rev, &challenge_sha, &aggs);
        for line in &report {
            writeln!(text, "# {line}").unwrap();
        }
        std::fs::write(&baseline_path, text).expect("write baseline.tsv");
        println!("wrote {}", baseline_path.display());
        return;
    }

    let expected = expected_keys(&rows);
    let baseline = parse_baseline(
        &std::fs::read_to_string(&baseline_path)
            .expect("read baseline.tsv (run with JA_ZH_EVAL_WRITE_BASELINE=1 to create it)"),
        &expected,
    )
    .unwrap_or_else(|e| panic!("baseline.tsv: {e}"));
    assert_eq!(
        baseline.challenge_sha, challenge_sha,
        "challenge.tsv changed since baseline.tsv was written. \
         Merge the reflected challenge change first. Then measure a clean, named main \
         with JA_ZH_EVAL_WRITE_BASELINE=1. Submit the generated baseline.tsv alone in a separate PR."
    );
    let current: BTreeMap<&str, f64> = aggs.iter().map(|(k, a)| (k.as_str(), a.chrf())).collect();
    let mut failures = Vec::new();
    for key in &expected {
        let base = baseline.chrf[key];
        match current.get(key.as_str()) {
            None => failures.push(format!("{key}: missing from this run")),
            Some(&now) if chrf_below_baseline(key, now, base) => {
                failures.push(format!("{key}: chrF {now:.2} < baseline {base:.2}"));
            }
            Some(_) => {}
        }
    }
    assert!(
        failures.is_empty(),
        "chrF ratchet failed (overall and set/dev must not drop at baseline precision; other keys allow {CHRF_TOLERANCE} points):\n{}",
        failures.join("\n")
    );
}
