// SPDX-License-Identifier: Apache-2.0
//! Vocabulary of the synthetic English grammar.

pub(super) struct Noun {
    pub(super) sg: &'static str,
    pub(super) pl: &'static str,
    pub(super) animate: bool,
}

pub(super) const fn n(sg: &'static str, pl: &'static str, animate: bool) -> Noun {
    Noun { sg, pl, animate }
}

pub(super) const NOUNS: &[Noun] = &[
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

/// Animate nouns with regular plurals that no training generator uses: only
/// the `unseen_nouns` agreement condition draws them.
pub(super) const UNSEEN_NOUNS: &[Noun] = &[
    n("pilot", "pilots", true),
    n("dancer", "dancers", true),
    n("tailor", "tailors", true),
    n("hunter", "hunters", true),
    n("plumber", "plumbers", true),
    n("lawyer", "lawyers", true),
    n("poet", "poets", true),
    n("miner", "miners", true),
    n("knight", "knights", true),
    n("pirate", "pirates", true),
    n("rabbit", "rabbits", true),
    n("parrot", "parrots", true),
    n("camel", "camels", true),
    n("tiger", "tigers", true),
];

pub(super) const ADJECTIVES: &[&str] = &[
    "small", "old", "quiet", "bright", "careful", "tall", "young", "gentle", "strange", "busy", "clever", "tired",
    "happy", "brave", "red", "green", "heavy", "distant", "ancient", "calm",
];

/// (third person singular, plural) forms.
pub(super) const INTRANSITIVE: &[(&str, &str)] = &[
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

pub(super) const TRANSITIVE: &[(&str, &str)] = &[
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

pub(super) const ADVERBS: &[&str] = &["quietly", "slowly", "often", "rarely", "today", "again", "carefully"];
pub(super) const PREPOSITIONS: &[&str] = &["near", "behind", "with", "beside", "above"];
pub(super) const DET_SG: &[&str] = &["the", "a", "this", "every", "one"];
pub(super) const DET_PL: &[&str] = &["the", "these", "some", "many", "two", "those"];
