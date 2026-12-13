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

const GLOSSARY_PROHIBITION_HEADER: &str = "id\tset\tgenre\tja\tempty_zh_hant\tempty_zh_hant_alt\tglossary_zh_hant\tglossary_zh_hant_alt\tterm_surface\tterm_target";

#[test]
fn glossary_prohibition_dev_bank_accepts_only_complete_dev_rows() {
    let row = "gp1\tdev\tdialogue\tここでたばこを吸わないでください。\t請勿在這裡抽菸。\t\t這裡禁止抽菸。\t\t吸わない\t禁止抽菸";
    let rows =
        parse_glossary_prohibition_dev(&format!("{GLOSSARY_PROHIBITION_HEADER}\n{row}\n")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].empty_row.set, Split::Dev);
    assert_eq!(rows[0].surface, "吸わない");
    assert_eq!(rows[0].target, "禁止抽菸");
    assert_eq!(rows[0].specified_row.refs, ["這裡禁止抽菸。"]);

    assert!(
        parse_glossary_prohibition_dev(&format!("{GLOSSARY_PROHIBITION_HEADER}\n{row}\n{row}\n"))
            .is_err()
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen("\tdev\t", "\ttest\t", 1)
        ))
        .is_err()
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen("\t吸わない\t", "\t\t", 1)
        ))
        .is_err()
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen("這裡禁止抽菸。", "請勿在這裡抽菸。", 1)
        ))
        .is_err()
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen(
                "ここでたばこを吸わないでください。",
                "ここでお待ちください。",
                1
            )
        ))
        .is_err(),
        "term surface must occur in the Japanese source"
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen(
                "ここでたばこを吸わないでください。",
                "ここでたばこを吸わないでください。家でもたばこを吸わないでください。",
                1
            )
        ))
        .is_err(),
        "each Japanese source must contain exactly one target term surface"
    );
    assert!(
        parse_glossary_prohibition_dev(&format!(
            "{GLOSSARY_PROHIBITION_HEADER}\n{}\n",
            row.replacen(
                "\t這裡禁止抽菸。\t\t吸わない",
                "\t這裡禁止抽菸。\t請勿在這裡抽菸。\t吸わない",
                1
            )
        ))
        .is_err(),
        "every non-empty specified reference must contain the full term target"
    );
}

struct GlossaryProhibitionRow {
    empty_row: Row,
    specified_row: Row,
    surface: String,
    target: String,
}

fn parse_glossary_prohibition_dev(text: &str) -> Result<Vec<GlossaryProhibitionRow>, String> {
    if text
        .lines()
        .skip(1)
        .any(|line| !line.trim().is_empty() && line.split('\t').nth(1) != Some("dev"))
    {
        return Err("expected only dev rows".to_owned());
    }
    let mut lines = text.lines();
    if lines.next() != Some(GLOSSARY_PROHIBITION_HEADER) {
        return Err("glossary_prohibition_dev.tsv header mismatch".to_owned());
    }
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    let mut glossary = BTreeMap::new();
    for (idx, line) in lines.enumerate() {
        let lineno = idx + 2;
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 10 {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: expected 10 columns, got {}",
                cols.len()
            ));
        }
        if !seen.insert(cols[0].to_owned()) {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: duplicate id"
            ));
        }
        if [
            cols[0], cols[2], cols[3], cols[4], cols[6], cols[8], cols[9],
        ]
        .into_iter()
        .any(is_blank)
        {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: required value is blank"
            ));
        }
        if cols[3].matches(cols[8]).count() != 1 {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: expected exactly one term surface in the Japanese source"
            ));
        }
        if !glossary
            .insert(cols[8].to_owned(), cols[9].to_owned())
            .is_none_or(|target| target == cols[9])
        {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: conflicting target for term"
            ));
        }
        let empty_refs = if is_blank(cols[5]) {
            vec![cols[4].to_owned()]
        } else {
            vec![cols[4].to_owned(), cols[5].to_owned()]
        };
        let specified_refs = if is_blank(cols[7]) {
            vec![cols[6].to_owned()]
        } else {
            vec![cols[6].to_owned(), cols[7].to_owned()]
        };
        if !specified_refs
            .iter()
            .all(|reference| reference.contains(cols[9]))
        {
            return Err(format!(
                "glossary_prohibition_dev.tsv line {lineno}: every specified reference must include the full term target"
            ));
        }
        rows.push(GlossaryProhibitionRow {
            empty_row: Row {
                id: cols[0].to_owned(),
                set: Split::Dev,
                phenomenon: "glossary_prohibition".to_owned(),
                ja: cols[3].to_owned(),
                refs: empty_refs,
            },
            specified_row: Row {
                id: cols[0].to_owned(),
                set: Split::Dev,
                phenomenon: "glossary_prohibition".to_owned(),
                ja: cols[3].to_owned(),
                refs: specified_refs,
            },
            surface: cols[8].to_owned(),
            target: cols[9].to_owned(),
        });
    }
    if rows.is_empty() {
        return Err("glossary_prohibition_dev.tsv has no dev rows".to_owned());
    }
    Ok(rows)
}

fn glossary_prohibition_config(rows: &[GlossaryProhibitionRow]) -> (TranslationGlossary, String) {
    let terms: BTreeMap<&str, &str> = rows
        .iter()
        .map(|row| (row.surface.as_str(), row.target.as_str()))
        .collect();
    let mut glossary = TranslationGlossary::new();
    let mut config = String::new();
    for (surface, target) in terms {
        writeln!(config, "{surface}\t{target}").unwrap();
        glossary.domain_terms.push(GlossaryEntry {
            canonical: surface.to_owned(),
            surfaces: vec![surface.to_owned()],
            targets: [(TargetVariant::ZhHant, target.to_owned())].into(),
            ..Default::default()
        });
    }
    (glossary, sha256_hex(&config))
}

#[test]
fn ja_zh_hant_glossary_prohibition_dev_report() {
    let path = data_dir().join("glossary_prohibition_dev.tsv");
    let bank = std::fs::read_to_string(path).expect("read glossary_prohibition_dev.tsv");
    let examples = parse_glossary_prohibition_dev(&bank)
        .unwrap_or_else(|e| panic!("glossary_prohibition_dev.tsv: {e}"));
    let empty_rows: Vec<_> = examples
        .iter()
        .map(|example| example.empty_row.clone())
        .collect();
    let specified_rows: Vec<_> = examples
        .iter()
        .map(|example| example.specified_row.clone())
        .collect();
    let (glossary, glossary_sha) = glossary_prohibition_config(&examples);
    let empty = TranslationGlossary::new();
    let empty_scores: Vec<_> = empty_rows
        .iter()
        .map(|row| score_row(row, &empty))
        .collect();
    let glossary_scores: Vec<_> = specified_rows
        .iter()
        .map(|row| score_row(row, &glossary))
        .collect();

    println!(
        "report\tglossary_prohibition_bank_sha256\t{}",
        sha256_hex(&bank)
    );
    println!("report\tglossary_prohibition_config_sha256\t{glossary_sha}");
    for (name, rows, scores) in [
        ("empty_control", &empty_rows, empty_scores),
        ("specified_glossary", &specified_rows, glossary_scores),
    ] {
        let aggregate = aggregate(rows, &scores);
        let (_, values) = aggregate
            .iter()
            .find(|(key, _)| key == "dev/glossary_prohibition")
            .expect("glossary prohibition aggregate");
        println!(
            "report\tglossary_prohibition_{name}\tn={}\tchrF={:.2}\texact={}/{}",
            values.n,
            values.chrf(),
            values.exact,
            values.n,
        );
        assert_eq!(
            values.errors, 0,
            "translation errors in glossary prohibition {name}"
        );
    }

    let options = TranslateOptions::new(TargetVariant::ZhHant);
    let mut actual_hits = 0;
    let mut source_matches = 0;
    let mut target_matches = 0;
    let mut valid_hits = 0;
    let mut span_mismatches = 0;
    for example in &examples {
        let doc = analyze_and_translate(
            &example.specified_row.ja,
            &options,
            &glossary,
            None,
            Backend::Onnx,
        )
        .expect("translation for glossary hit report");
        for hit in doc
            .glossary_hits
            .iter()
            .filter(|hit| hit.kind == GlossaryKind::DomainTerm && hit.canonical == example.surface)
        {
            actual_hits += 1;
            let source_slice: String = example
                .specified_row
                .ja
                .chars()
                .skip(hit.source_span.start_char)
                .take(hit.source_span.end_char - hit.source_span.start_char)
                .collect();
            let target_slice: String = doc
                .target_text
                .chars()
                .skip(hit.target_span.start_char)
                .take(hit.target_span.end_char - hit.target_span.start_char)
                .collect();
            let source_matches_term = source_slice == example.surface;
            let target_matches_gloss = target_slice == example.target;
            source_matches += usize::from(source_matches_term);
            target_matches += usize::from(target_matches_gloss);
            valid_hits += usize::from(source_matches_term && target_matches_gloss);
            span_mismatches += usize::from(!source_matches_term || !target_matches_gloss);
        }
    }
    println!(
        "report\tglossary_prohibition_term_hits\tactual={actual_hits}/{}\tsource={source_matches}\ttarget={target_matches}\tvalid={valid_hits}\tspan_mismatches={span_mismatches}",
        examples.len()
    );
}
