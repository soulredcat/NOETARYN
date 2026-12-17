// SPDX-License-Identifier: Apache-2.0
//! Synthetic, locally generated data for G1. Every byte comes from this
//! program and its seeds: no third-party text (rights are unambiguous) and
//! the generating distribution is fully known, so held-out results can be
//! interpreted exactly. Natural language is English only (ADR-018).
//!
//! * English: an original grammar with number agreement that must hold
//!   across prepositional phrases and relative clauses (long-distance
//!   dependencies an n-gram model cannot see).
//! * Reasoning families: string reversal, decimal addition and multi-hop
//!   variable binding, each with an in-distribution held-out split and an
//!   out-of-distribution (longer / more hops) split.
//!
//! Seeds for every split are private (ADR-017): publishing this generator
//! does not publish the data.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

pub const GENERATOR_VERSION: &str = "noetaryn-synth/1";

struct Noun {
    sg: &'static str,
    pl: &'static str,
    animate: bool,
}

const fn n(sg: &'static str, pl: &'static str, animate: bool) -> Noun {
    Noun { sg, pl, animate }
}

const NOUNS: &[Noun] = &[
    n("cat", "cats", true),
    n("dog", "dogs", true),
    n("bird", "birds", true),
    n("child", "children", true),
    n("teacher", "teachers", true),
    n("farmer", "farmers", true),
    n("robot", "robots", true),
    n("engineer", "engineers", true),
    n("student", "students", true),
    n("doctor", "doctors", true),
    n("painter", "painters", true),
    n("sailor", "sailors", true),
    n("horse", "horses", true),
    n("writer", "writers", true),
    n("baker", "bakers", true),
    n("fox", "foxes", true),
    n("mouse", "mice", true),
    n("woman", "women", true),
    n("man", "men", true),
    n("wolf", "wolves", true),
    n("scientist", "scientists", true),
    n("river", "rivers", false),
    n("city", "cities", false),
    n("tree", "trees", false),
    n("house", "houses", false),
    n("village", "villages", false),
    n("mountain", "mountains", false),
    n("garden", "gardens", false),
    n("machine", "machines", false),
    n("lamp", "lamps", false),
    n("bridge", "bridges", false),
    n("boat", "boats", false),
];

const ADJECTIVES: &[&str] = &[
    "small", "old", "quiet", "bright", "careful", "tall", "young", "gentle", "strange", "busy", "clever", "tired",
    "happy", "brave", "red", "green", "heavy", "distant", "ancient", "calm",
];

/// (third person singular, plural) forms.
const INTRANSITIVE: &[(&str, &str)] = &[
    ("sleeps", "sleep"),
    ("runs", "run"),
    ("waits", "wait"),
    ("sings", "sing"),
    ("laughs", "laugh"),
    ("works", "work"),
    ("rests", "rest"),
    ("smiles", "smile"),
    ("travels", "travel"),
    ("listens", "listen"),
];

const TRANSITIVE: &[(&str, &str)] = &[
    ("sees", "see"),
    ("follows", "follow"),
    ("helps", "help"),
    ("finds", "find"),
    ("watches", "watch"),
    ("visits", "visit"),
    ("admires", "admire"),
    ("remembers", "remember"),
    ("paints", "paint"),
    ("builds", "build"),
];

const ADVERBS: &[&str] = &["quietly", "slowly", "often", "rarely", "today", "again", "carefully"];
const PREPOSITIONS: &[&str] = &["near", "behind", "with", "beside", "above"];
const DET_SG: &[&str] = &["the", "a", "this", "every", "one"];
const DET_PL: &[&str] = &["the", "these", "some", "many", "two", "those"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Num {
    Sg,
    Pl,
}

impl Num {
    fn random(rng: &mut Rng) -> Self {
        if rng.chance(0.5) {
            Self::Sg
        } else {
            Self::Pl
        }
    }
    fn flip(self) -> Self {
        match self {
            Self::Sg => Self::Pl,
            Self::Pl => Self::Sg,
        }
    }
    fn pick<'a>(self, pair: &(&'a str, &'a str)) -> &'a str {
        match self {
            Self::Sg => pair.0,
            Self::Pl => pair.1,
        }
    }
}

/// How the subject noun phrase is modified in an agreement test sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgreementCondition {
    /// No material between subject head and verb.
    Simple,
    /// Prepositional phrase whose noun has the opposite number.
    PrepositionalAttractor,
    /// Object relative clause whose subject has the opposite number.
    RelativeClauseAttractor,
}

#[derive(Debug, Clone, Copy)]
enum Modifier {
    None,
    Pp(Num),
    SubjectRc,
    ObjectRc(Num),
}

struct Grammar<'r> {
    rng: &'r mut Rng,
}

impl Grammar<'_> {
    fn noun(&mut self, animate: Option<bool>) -> &'static Noun {
        loop {
            let n = self.rng.pick(NOUNS);
            if animate.is_none_or(|a| a == n.animate) {
                return n;
            }
        }
    }

    fn np_with(&mut self, num: Num, animate: Option<bool>, depth: u32, modifier: Modifier, out: &mut Vec<&'static str>) {
        let det = *self.rng.pick(if num == Num::Sg { DET_SG } else { DET_PL });
        let start = out.len();
        out.push(det);
        if self.rng.chance(0.35) {
            out.push(self.rng.pick(ADJECTIVES));
        }
        let noun = self.noun(animate);
        out.push(num.pick(&(noun.sg, noun.pl)));
        if det == "a" && out[start + 1].starts_with(['a', 'e', 'i', 'o', 'u']) {
            out[start] = "an";
        }
        match modifier {
            Modifier::None => {}
            Modifier::Pp(inner) => {
                out.push(self.rng.pick(PREPOSITIONS));
                let m = self.random_modifier(depth + 1, None);
                self.np_with(inner, None, depth + 1, m, out);
            }
            Modifier::SubjectRc => {
                out.push("that");
                self.vp(num, depth + 1, out);
            }
            Modifier::ObjectRc(inner) => {
                out.push("that");
                let m = self.random_modifier(depth + 1, Some(true));
                self.np_with(inner, Some(true), depth + 1, m, out);
                out.push(inner.pick(self.rng.pick(TRANSITIVE)));
            }
        }
    }

    fn random_modifier(&mut self, depth: u32, head_animate: Option<bool>) -> Modifier {
        let p = match depth {
            0 => 0.45,
            1 => 0.15,
            _ => 0.0,
        };
        if !self.rng.chance(p) {
            return Modifier::None;
        }
        match self.rng.index(3) {
            0 => Modifier::Pp(Num::random(self.rng)),
            1 if head_animate == Some(true) => Modifier::SubjectRc,
            _ => Modifier::ObjectRc(Num::random(self.rng)),
        }
    }

    fn np(&mut self, num: Num, animate: Option<bool>, depth: u32, out: &mut Vec<&'static str>) {
        let m = self.random_modifier(depth, animate);
        self.np_with(num, animate, depth, m, out);
    }

    fn vp(&mut self, num: Num, depth: u32, out: &mut Vec<&'static str>) {
        if self.rng.chance(0.55) {
            out.push(num.pick(self.rng.pick(TRANSITIVE)));
            let object_num = Num::random(self.rng);
            self.np(object_num, None, depth + 1, out);
        } else {
            out.push(num.pick(self.rng.pick(INTRANSITIVE)));
        }
    }

    fn sentence(&mut self) -> String {
        let mut words = Vec::with_capacity(24);
        let num = Num::random(self.rng);
        self.np(num, Some(true), 0, &mut words);
        self.vp(num, 0, &mut words);
        if self.rng.chance(0.2) {
            words.push(self.rng.pick(ADVERBS));
        }
        finish_sentence(&words)
    }

    /// A grammatical sentence and the same sentence with the main verb's
    /// number flipped.
    fn agreement_pair(&mut self, condition: AgreementCondition) -> (String, String) {
        let num = Num::random(self.rng);
        let modifier = match condition {
            AgreementCondition::Simple => Modifier::None,
            AgreementCondition::PrepositionalAttractor => Modifier::Pp(num.flip()),
            AgreementCondition::RelativeClauseAttractor => Modifier::ObjectRc(num.flip()),
        };
        let mut words = Vec::with_capacity(24);
        // Depth 1 keeps the attractor phrase itself unmodified and short.
        self.np_with(num, Some(true), 1, modifier, &mut words);
        let verb = *self.rng.pick(INTRANSITIVE);
        let adverb = self.rng.chance(0.3).then(|| *self.rng.pick(ADVERBS));
        let mut good = words.clone();
        good.push(num.pick(&verb));
        let mut bad = words;
        bad.push(num.flip().pick(&verb));
        if let Some(a) = adverb {
            good.push(a);
            bad.push(a);
        }
        (finish_sentence(&good), finish_sentence(&bad))
    }
}

fn finish_sentence(words: &[&str]) -> String {
    let mut s = words.join(" ");
    if let Some(first) = s.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    s.push('.');
    s
}

/// Splits a document into its sentences (each ends with '.').
pub fn sentences(doc: &str) -> impl Iterator<Item = &str> {
    doc.split_inclusive('.').map(str::trim).filter(|s| !s.is_empty())
}

pub fn english_document(rng: &mut Rng) -> String {
    let count = rng.range(2, 6) as usize;
    let mut g = Grammar { rng };
    (0..count).map(|_| g.sentence()).collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Reverse,
    Add,
    Chain,
}

impl Family {
    pub const ALL: [Family; 3] = [Family::Reverse, Family::Add, Family::Chain];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Reverse => "reverse",
            Self::Add => "add",
            Self::Chain => "chain",
        }
    }

    /// Prompt prefix of the family.
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Reverse => "rev:",
            Self::Add => "add:",
            Self::Chain => "chain:",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Example {
    pub family: Family,
    pub prompt: String,
    pub answer: String,
}

impl Example {
    pub fn text(&self) -> String {
        format!("{}{}", self.prompt, self.answer)
    }
}

/// Difficulty band: in-distribution (training and IID test) or harder (OOD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Band {
    InDistribution,
    OutOfDistribution,
}

impl Band {
    /// The ranges of the G1 bands.
    pub const fn difficulty(self) -> Difficulty {
        match self {
            Self::InDistribution => Difficulty { reverse_length: [3, 8], add_digits: [1, 3], chain_hops: [1, 3] },
            Self::OutOfDistribution => Difficulty { reverse_length: [9, 10], add_digits: [4, 4], chain_hops: [4, 4] },
        }
    }
}

/// Inclusive difficulty ranges per family: string length for `reverse`,
/// operand digits for `add`, hops for `chain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difficulty {
    pub reverse_length: [u64; 2],
    pub add_digits: [u64; 2],
    pub chain_hops: [u64; 2],
}

/// Largest supported values: reversal and addition answers must fit the
/// answer budget of an exam, and a chain needs `hops + 3` distinct letters.
pub const MAX_REVERSE_LENGTH: u64 = 64;
pub const MAX_ADD_DIGITS: u64 = 18;
pub const MAX_CHAIN_HOPS: u64 = 23;

impl Difficulty {
    pub fn validate(&self) -> Result<(), String> {
        for (name, [lo, hi], min, max) in [
            ("reverse_length", self.reverse_length, 1, MAX_REVERSE_LENGTH),
            ("add_digits", self.add_digits, 1, MAX_ADD_DIGITS),
            ("chain_hops", self.chain_hops, 1, MAX_CHAIN_HOPS),
        ] {
            if lo < min || hi > max || lo > hi {
                return Err(format!("{name} [{lo}, {hi}] must satisfy {min} <= lo <= hi <= {max}"));
            }
        }
        Ok(())
    }
}

fn reverse(rng: &mut Rng, d: &Difficulty) -> Example {
    let len = rng.range(d.reverse_length[0], d.reverse_length[1]);
    let s: String = (0..len).map(|_| (b'a' + rng.below(26) as u8) as char).collect();
    Example { family: Family::Reverse, prompt: format!("rev:{s}="), answer: s.chars().rev().collect() }
}

fn number_with_digits(rng: &mut Rng, digits: u32) -> u64 {
    if digits == 1 {
        rng.range(0, 9)
    } else {
        rng.range(10u64.pow(digits - 1), 10u64.pow(digits) - 1)
    }
}

fn add(rng: &mut Rng, d: &Difficulty) -> Example {
    let [lo, hi] = d.add_digits;
    let da = rng.range(lo, hi) as u32;
    let a = number_with_digits(rng, da);
    let db = rng.range(lo, hi) as u32;
    let b = number_with_digits(rng, db);
    Example { family: Family::Add, prompt: format!("add:{a}+{b}="), answer: (a + b).to_string() }
}

fn chain(rng: &mut Rng, d: &Difficulty) -> Example {
    // A fixed hop count draws nothing, as in the G1 generator.
    let [lo, hi] = d.chain_hops;
    let hops = if lo == hi { lo as usize } else { rng.range(lo, hi) as usize };
    let mut letters: Vec<char> = ('a'..='z').collect();
    rng.shuffle(&mut letters);
    let value = rng.below(10);
    let chain_vars = &letters[..=hops];
    let mut statements = vec![format!("{}={value}", chain_vars[0])];
    for w in chain_vars.windows(2) {
        statements.push(format!("{}={}", w[1], w[0]));
    }
    // A distractor chain with its own value.
    let d = &letters[hops + 1..hops + 3];
    statements.push(format!("{}={}", d[0], rng.below(10)));
    statements.push(format!("{}={}", d[1], d[0]));
    rng.shuffle(&mut statements);
    Example {
        family: Family::Chain,
        prompt: format!("chain:{};?{}=", statements.join(";"), chain_vars[hops]),
        answer: value.to_string(),
    }
}

/// [`example`] in the answer format of `config`.
fn configured_example(rng: &mut Rng, family: Family, band: Band, config: &SynthConfig) -> Example {
    let mut ex = example(rng, family, band);
    if family == Family::Add && config.add_answer_lsd_first {
        ex.answer = ex.answer.chars().rev().collect();
    }
    if family == Family::Chain && config.chain_answer_trace {
        ex.answer = chain_trace(&ex.prompt).expect("generated chains are well formed");
    }
    ex
}

pub fn example(rng: &mut Rng, family: Family, band: Band) -> Example {
    example_at(rng, family, &band.difficulty())
}

/// An example with canonical answer (addition most-significant digit first,
/// chain answer the value alone) drawn from explicit difficulty ranges.
pub fn example_at(rng: &mut Rng, family: Family, d: &Difficulty) -> Example {
    match family {
        Family::Reverse => reverse(rng, d),
        Family::Add => add(rng, d),
        Family::Chain => chain(rng, d),
    }
}

/// Family of a reasoning prompt, by its prefix.
pub fn family_of(prompt: &str) -> Option<Family> {
    Family::ALL.into_iter().find(|f| prompt.starts_with(f.prefix()))
}

/// Key under which two items count as the same problem, so an exam never
/// contains a training problem in another surface form:
/// * `add`: the unordered operand pair (a+b and b+a are one problem);
/// * `chain`: the set of statements and the queried variable (statement
///   order does not change the problem);
/// * `reverse`: the string.
///
/// Returns `None` for text that is not a well-formed reasoning prompt.
pub fn semantic_key(prompt: &str) -> Option<String> {
    let family = family_of(prompt)?;
    let body = prompt.strip_prefix(family.prefix())?.strip_suffix('=')?;
    match family {
        Family::Reverse => (!body.is_empty() && body.bytes().all(|b| b.is_ascii_lowercase())).then(|| format!("reverse:{body}")),
        Family::Add => {
            let (a, b) = body.split_once('+')?;
            let parse = |t: &str| (!t.is_empty() && t.bytes().all(|c| c.is_ascii_digit())).then(|| t.parse::<u64>().ok()).flatten();
            let (a, b) = (parse(a)?, parse(b)?);
            Some(format!("add:{}+{}", a.min(b), a.max(b)))
        }
        Family::Chain => {
            let (statements, query) = body.split_once(";?")?;
            let mut list: Vec<&str> = statements.split(';').collect();
            if query.is_empty() || list.iter().any(|s| s.is_empty()) {
                return None;
            }
            list.sort_unstable();
            Some(format!("chain:{}?{query}", list.join(";")))
        }
    }
}

/// The lookup path of a chain prompt as a trace answer: every variable
/// passed from the query to the value, then the value, comma-separated
/// (`chain:c=a;a=7;b=c;?b=` gives `c,a,7`). The final answer is the text
/// after the last comma.
pub fn chain_trace(prompt: &str) -> Option<String> {
    let body = prompt.strip_prefix(Family::Chain.prefix())?.strip_suffix('=')?;
    let (statements, query) = body.split_once(";?")?;
    let mut binding: HashMap<&str, &str> = HashMap::new();
    for s in statements.split(';') {
        let (var, value) = s.split_once('=')?;
        binding.insert(var, value);
    }
    let mut trace = Vec::new();
    let mut current = query;
    while let Some(&next) = binding.get(current) {
        trace.push(next);
        if next.bytes().all(|b| b.is_ascii_digit()) {
            return Some(trace.join(","));
        }
        if trace.len() > binding.len() {
            return None;
        }
        current = next;
    }
    None
}

/// A grammatical sentence and its number-flipped twin for `condition`.
pub fn agreement_pair(rng: &mut Rng, condition: AgreementCondition) -> (String, String) {
    Grammar { rng }.agreement_pair(condition)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgreementPair {
    pub condition: AgreementCondition,
    pub grammatical: String,
    pub ungrammatical: String,
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(b: &bool) -> bool {
    !*b
}

/// Sizes of every split. Seeds are separate and private. Format options
/// added after G1 are omitted from records when off, so earlier records
/// regenerate byte for byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SynthConfig {
    pub english_train_bytes: u64,
    pub english_valid_documents: usize,
    pub english_test_documents: usize,
    pub reasoning_train_per_family: usize,
    pub reasoning_test_per_family: usize,
    pub reasoning_ood_per_family: usize,
    pub agreement_pairs_per_condition: usize,
    /// Write addition answers least-significant digit first, so carries are
    /// produced in generation order (absent in G1 records: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub add_answer_lsd_first: bool,
    /// Write chain answers as their lookup trace ([`chain_trace`]) instead
    /// of the value alone (absent in G1 and G1b records: false).
    #[serde(default, skip_serializing_if = "is_false")]
    pub chain_answer_trace: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitSeeds {
    pub train: u64,
    pub valid: u64,
    pub test: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SplitAudit {
    pub english_train_duplicates_rejected: u64,
    pub english_heldout_rejected_as_seen: u64,
    pub reasoning_train_duplicates_rejected: u64,
    pub reasoning_test_rejected_as_seen: u64,
    pub agreement_rejected_as_seen: u64,
    /// Fraction of held-out English test sentences that also occur somewhere
    /// in training documents (documents are disjoint; short sentences recur).
    pub english_test_sentence_overlap: f64,
    /// Exact cross-split collisions remaining after filtering (must be 0).
    pub collisions: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Corpus {
    pub english_train: Vec<String>,
    pub reasoning_train: Vec<Example>,
    pub english_valid: Vec<String>,
    pub english_test: Vec<String>,
    pub reasoning_test: Vec<Example>,
    pub reasoning_ood: Vec<Example>,
    pub agreement: Vec<AgreementPair>,
    pub audit: SplitAudit,
}

impl Corpus {
    pub fn generate(config: &SynthConfig, seeds: &SplitSeeds) -> Self {
        let mut audit = SplitAudit::default();

        let mut rng = Rng::stream(seeds.train, "english");
        let mut seen_docs = HashSet::new();
        let mut english_train = Vec::new();
        let mut bytes = 0u64;
        while bytes < config.english_train_bytes {
            let doc = english_document(&mut rng);
            if seen_docs.insert(doc.clone()) {
                bytes += doc.len() as u64 + 1;
                english_train.push(doc);
            } else {
                audit.english_train_duplicates_rejected += 1;
            }
        }
        let train_sentences: HashSet<&str> = english_train.iter().flat_map(|d| sentences(d)).collect();

        let heldout = |seed: u64, label: &str, count: usize, audit: &mut SplitAudit, seen: &mut HashSet<String>| {
            let mut rng = Rng::stream(seed, label);
            let mut docs = Vec::with_capacity(count);
            while docs.len() < count {
                let doc = english_document(&mut rng);
                if seen.insert(doc.clone()) {
                    docs.push(doc);
                } else {
                    audit.english_heldout_rejected_as_seen += 1;
                }
            }
            docs
        };
        let english_valid = heldout(seeds.valid, "english", config.english_valid_documents, &mut audit, &mut seen_docs);
        let english_test = heldout(seeds.test, "english", config.english_test_documents, &mut audit, &mut seen_docs);
        let (mut total, mut overlap) = (0u64, 0u64);
        for s in english_test.iter().flat_map(|d| sentences(d)) {
            total += 1;
            overlap += u64::from(train_sentences.contains(s));
        }
        audit.english_test_sentence_overlap = if total == 0 { 0.0 } else { overlap as f64 / total as f64 };

        let mut seen_prompts: HashSet<String> = HashSet::new();
        let mut reasoning_train = Vec::new();
        for family in Family::ALL {
            let mut rng = Rng::stream(seeds.train, family.name());
            let mut made = 0;
            while made < config.reasoning_train_per_family {
                let ex = configured_example(&mut rng, family, Band::InDistribution, config);
                if seen_prompts.insert(ex.prompt.clone()) {
                    reasoning_train.push(ex);
                    made += 1;
                } else {
                    audit.reasoning_train_duplicates_rejected += 1;
                }
            }
        }
        let mut heldout_examples = |band: Band, label: &str, count: usize, audit: &mut SplitAudit| {
            let mut out = Vec::new();
            for family in Family::ALL {
                let mut rng = Rng::stream(seeds.test, &format!("{label}/{}", family.name()));
                let mut made = 0;
                while made < count {
                    let ex = configured_example(&mut rng, family, band, config);
                    if seen_prompts.insert(ex.prompt.clone()) {
                        out.push(ex);
                        made += 1;
                    } else {
                        audit.reasoning_test_rejected_as_seen += 1;
                    }
                }
            }
            out
        };
        let reasoning_test = heldout_examples(Band::InDistribution, "iid", config.reasoning_test_per_family, &mut audit);
        let reasoning_ood = heldout_examples(Band::OutOfDistribution, "ood", config.reasoning_ood_per_family, &mut audit);

        let mut agreement = Vec::new();
        let mut seen_pairs = HashSet::new();
        for condition in [
            AgreementCondition::Simple,
            AgreementCondition::PrepositionalAttractor,
            AgreementCondition::RelativeClauseAttractor,
        ] {
            let mut rng = Rng::stream(seeds.test, &format!("agreement/{condition:?}"));
            let mut g = Grammar { rng: &mut rng };
            let mut made = 0;
            while made < config.agreement_pairs_per_condition {
                let (good, bad) = g.agreement_pair(condition);
                if train_sentences.contains(good.as_str()) || train_sentences.contains(bad.as_str()) || !seen_pairs.insert(good.clone()) {
                    audit.agreement_rejected_as_seen += 1;
                    continue;
                }
                agreement.push(AgreementPair { condition, grammatical: good, ungrammatical: bad });
                made += 1;
            }
        }

        let mut corpus = Self {
            english_train,
            reasoning_train,
            english_valid,
            english_test,
            reasoning_test,
            reasoning_ood,
            agreement,
            audit,
        };
        corpus.audit.collisions = corpus.count_collisions();
        corpus
    }

    /// Independent re-check: exact strings shared between training and any
    /// held-out split.
    pub fn count_collisions(&self) -> u64 {
        let train_docs: HashSet<&str> = self.english_train.iter().map(String::as_str).collect();
        let train_sentences: HashSet<&str> = self.english_train.iter().flat_map(|d| sentences(d)).collect();
        let train_prompts: HashSet<&str> = self.reasoning_train.iter().map(|e| e.prompt.as_str()).collect();
        let docs = self.english_valid.iter().chain(&self.english_test).filter(|d| train_docs.contains(d.as_str())).count();
        let valid: HashSet<&str> = self.english_valid.iter().map(String::as_str).collect();
        let valid_test = self.english_test.iter().filter(|d| valid.contains(d.as_str())).count();
        let prompts = self
            .reasoning_test
            .iter()
            .chain(&self.reasoning_ood)
            .filter(|e| train_prompts.contains(e.prompt.as_str()))
            .count();
        let pairs = self
            .agreement
            .iter()
            .filter(|p| train_sentences.contains(p.grammatical.as_str()) || train_sentences.contains(p.ungrammatical.as_str()))
            .count();
        (docs + valid_test + prompts + pairs) as u64
    }

    /// Negative control: the same reasoning training examples with answers
    /// permuted within each family, which destroys the prompt→answer rule
    /// while keeping answer formats and frequencies.
    pub fn shuffled_answer_control(&self, seed: u64) -> Vec<Example> {
        let mut out = self.reasoning_train.clone();
        for family in Family::ALL {
            let idx: Vec<usize> = (0..out.len()).filter(|&i| out[i].family == family).collect();
            let mut answers: Vec<String> = idx.iter().map(|&i| out[i].answer.clone()).collect();
            Rng::stream(seed, &format!("control/{}", family.name())).shuffle(&mut answers);
            for (&i, a) in idx.iter().zip(answers) {
                out[i].answer = a;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> SynthConfig {
        SynthConfig {
            english_train_bytes: 200_000,
            english_valid_documents: 50,
            english_test_documents: 100,
            reasoning_train_per_family: 2_000,
            reasoning_test_per_family: 200,
            reasoning_ood_per_family: 100,
            agreement_pairs_per_condition: 100,
            add_answer_lsd_first: false,
            chain_answer_trace: false,
        }
    }

    const SEEDS: SplitSeeds = SplitSeeds { train: 11, valid: 12, test: 13 };

    #[test]
    fn generation_is_deterministic_and_split_clean() {
        let a = Corpus::generate(&small(), &SEEDS);
        let b = Corpus::generate(&small(), &SEEDS);
        assert_eq!(a, b);
        assert_eq!(a.audit.collisions, 0);
        assert_eq!(a.count_collisions(), 0);
        assert_eq!(a.reasoning_train.len(), 6_000);
        assert_eq!(a.reasoning_test.len(), 600);
        assert_eq!(a.agreement.len(), 300);
        assert!(a.english_train.iter().map(|d| d.len()).sum::<usize>() >= 190_000);
        let c = Corpus::generate(&small(), &SplitSeeds { test: 99, ..SEEDS });
        assert_eq!(a.english_train, c.english_train, "the test seed does not affect training data");
        assert_ne!(a.english_test, c.english_test);
    }

    #[test]
    fn english_is_ascii_and_agrees() {
        let mut rng = Rng::new(5);
        for _ in 0..500 {
            let d = english_document(&mut rng);
            assert!(d.is_ascii() && d.ends_with('.'), "{d}");
            assert!(!d.contains(" a a") && !d.contains(" a o") && !d.contains("A a"), "article agreement: {d}");
        }
        let mut g = Grammar { rng: &mut rng };
        let (good, bad) = g.agreement_pair(AgreementCondition::PrepositionalAttractor);
        assert_ne!(good, bad);
        assert_eq!(good.split(' ').count(), bad.split(' ').count());
    }

    #[test]
    fn reasoning_answers_are_correct() {
        let mut rng = Rng::new(3);
        for _ in 0..300 {
            let e = example(&mut rng, Family::Add, Band::InDistribution);
            let (a, b) = e.prompt.trim_start_matches("add:").trim_end_matches('=').split_once('+').unwrap();
            assert_eq!(e.answer, (a.parse::<u64>().unwrap() + b.parse::<u64>().unwrap()).to_string());
            let r = example(&mut rng, Family::Reverse, Band::OutOfDistribution);
            let s = r.prompt.trim_start_matches("rev:").trim_end_matches('=');
            assert!((9..=10).contains(&s.len()));
            assert_eq!(r.answer, s.chars().rev().collect::<String>());
            let c = example(&mut rng, Family::Chain, Band::InDistribution);
            assert_eq!(resolve_chain(&c.prompt), c.answer);
        }
    }

    /// Reference solver used to check generated chain answers.
    fn resolve_chain(prompt: &str) -> String {
        let body = prompt.trim_start_matches("chain:");
        let (stmts, query) = body.split_once(";?").unwrap();
        let query = query.trim_end_matches('=');
        let map: std::collections::HashMap<&str, &str> = stmts.split(';').map(|s| s.split_once('=').unwrap()).collect();
        let mut cur = query;
        while let Some(next) = map.get(cur) {
            if next.parse::<u8>().is_ok() {
                return next.to_string();
            }
            cur = next;
        }
        panic!("unresolved chain {prompt}");
    }

    #[test]
    fn control_preserves_answer_multiset() {
        let corpus = Corpus::generate(&small(), &SEEDS);
        let control = corpus.shuffled_answer_control(1);
        for family in Family::ALL {
            let mut a: Vec<&str> = corpus.reasoning_train.iter().filter(|e| e.family == family).map(|e| e.answer.as_str()).collect();
            let mut b: Vec<&str> = control.iter().filter(|e| e.family == family).map(|e| e.answer.as_str()).collect();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
        }
        let changed = corpus.reasoning_train.iter().zip(&control).filter(|(x, y)| x.answer != y.answer).count();
        assert!(changed > corpus.reasoning_train.len() / 2);
    }

    #[test]
    fn semantic_keys_identify_surface_variants() {
        assert_eq!(semantic_key("add:73+63="), semantic_key("add:63+73="));
        assert_eq!(semantic_key("add:73+63=").as_deref(), Some("add:63+73"));
        assert_ne!(semantic_key("add:73+63="), semantic_key("add:73+64="));
        assert_eq!(semantic_key("chain:a=7;b=a;?b="), semantic_key("chain:b=a;a=7;?b="));
        assert_ne!(semantic_key("chain:a=7;b=a;?b="), semantic_key("chain:a=7;b=a;?a="));
        assert_eq!(semantic_key("rev:abc=").as_deref(), Some("reverse:abc"));
        for bad in ["add:7+=", "add:7+8", "rev:aB=", "chain:a=7", "chain:;?a=", "hello"] {
            assert_eq!(semantic_key(bad), None, "{bad}");
        }
    }

    #[test]
    fn chain_traces_follow_the_lookup_path() {
        assert_eq!(chain_trace("chain:c=a;a=7;x=4;b=c;y=x;?b=").as_deref(), Some("c,a,7"));
        assert_eq!(chain_trace("chain:a=3;?a=").as_deref(), Some("3"));
        assert_eq!(chain_trace("chain:a=b;b=a;?a="), None, "cycle");
        assert_eq!(chain_trace("chain:a=b;?a="), None, "unbound");
        let mut rng = Rng::new(5);
        for hops in 1..=MAX_CHAIN_HOPS {
            let d = Difficulty { reverse_length: [3, 3], add_digits: [1, 1], chain_hops: [hops, hops] };
            let e = example_at(&mut rng, Family::Chain, &d);
            let trace = chain_trace(&e.prompt).unwrap();
            assert_eq!(trace.rsplit(',').next(), Some(e.answer.as_str()));
            assert_eq!(trace.split(',').count() as u64, hops + 1);
            assert!(semantic_key(&e.prompt).is_some());
        }
    }

    #[test]
    fn difficulty_ranges_are_checked_and_respected() {
        assert!(Band::InDistribution.difficulty().validate().is_ok());
        assert!(Band::OutOfDistribution.difficulty().validate().is_ok());
        let bad = Difficulty { reverse_length: [5, 4], add_digits: [1, 2], chain_hops: [1, 2] };
        assert!(bad.validate().is_err());
        let too_long = Difficulty { reverse_length: [3, 4], add_digits: [1, MAX_ADD_DIGITS + 1], chain_hops: [1, 2] };
        assert!(too_long.validate().is_err());
        let d = Difficulty { reverse_length: [11, 12], add_digits: [5, 6], chain_hops: [5, 6] };
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let r = example_at(&mut rng, Family::Reverse, &d);
            assert!((11..=12).contains(&r.answer.len()));
            let a = example_at(&mut rng, Family::Add, &d);
            let (x, y) = a.prompt[4..a.prompt.len() - 1].split_once('+').unwrap();
            assert!((5..=6).contains(&x.len()) && (5..=6).contains(&y.len()));
            assert_eq!(a.answer, (x.parse::<u64>().unwrap() + y.parse::<u64>().unwrap()).to_string());
        }
    }
}
