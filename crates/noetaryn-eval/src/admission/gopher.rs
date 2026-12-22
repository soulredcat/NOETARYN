// SPDX-License-Identifier: Apache-2.0
//! The Gopher quality and repetition rules (Rae et al., arXiv:2112.11446,
//! appendix A), the rule half of A1's alternative arm. Words are separated
//! by white space; dialogues keep `en-v1`'s six-word floor.

use std::collections::HashMap;

const STOP_WORDS: [&str; 8] = ["the", "be", "to", "of", "and", "that", "have", "with"];

fn duplicate_share(parts: &[&str]) -> (f64, f64) {
    let (mut seen, mut lines, mut chars) = (HashMap::new(), 0usize, 0usize);
    for part in parts {
        let count = seen.entry(*part).or_insert(0usize);
        *count += 1;
        if *count > 1 {
            lines += 1;
            chars += part.len();
        }
    }
    let total: usize = parts.iter().map(|p| p.len()).sum();
    (lines as f64 / parts.len().max(1) as f64, chars as f64 / total.max(1) as f64)
}

fn gram_shares(words: &[&str], n: usize) -> (f64, f64) {
    let total: usize = words.iter().map(|w| w.len()).sum();
    if words.len() < n || total == 0 {
        return (0.0, 0.0);
    }
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    words.windows(n).for_each(|g| *counts.entry(g).or_default() += 1);
    let top = counts.iter().filter(|(_, &c)| c > 1).map(|(g, &c)| c * g.iter().map(|w| w.len()).sum::<usize>()).max().unwrap_or(0);
    let mut covered = vec![false; words.len()];
    for (i, g) in words.windows(n).enumerate() {
        if counts[g] > 1 {
            covered[i..i + n].iter_mut().for_each(|c| *c = true);
        }
    }
    let duplicated: usize = words.iter().zip(&covered).filter(|(_, &c)| c).map(|(w, _)| w.len()).sum();
    (top as f64 / total as f64, duplicated as f64 / total as f64)
}

/// The first Gopher rule `text` fails, if any.
pub(super) fn reject(text: &str, dialogue: bool) -> Option<&'static str> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let n = words.len();
    if if dialogue { n < 6 } else { !(50..=100_000).contains(&n) } {
        return Some("gopher_words");
    }
    let mean = words.iter().map(|w| w.chars().count()).sum::<usize>() as f64 / n as f64;
    if !(3.0..=10.0).contains(&mean) {
        return Some("gopher_word_length");
    }
    let symbols = text.matches('#').count() + text.matches("...").count() + text.matches('…').count();
    if symbols as f64 > 0.1 * n as f64 {
        return Some("gopher_symbols");
    }
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let bullets = lines.iter().filter(|l| l.starts_with(['•', '-', '*', '·'])).count();
    let ellipses = lines.iter().filter(|l| l.ends_with("...") || l.ends_with('…')).count();
    if bullets as f64 > 0.9 * lines.len() as f64 || ellipses as f64 > 0.3 * lines.len() as f64 {
        return Some("gopher_lines");
    }
    if (words.iter().filter(|w| w.chars().any(char::is_alphabetic)).count() as f64) < 0.8 * n as f64 {
        return Some("gopher_alphabetic");
    }
    let lower: Vec<String> = words.iter().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).collect();
    if STOP_WORDS.iter().filter(|s| lower.iter().any(|w| w == *s)).count() < 2 {
        return Some("gopher_stop_words");
    }
    let paragraphs: Vec<&str> = text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()).collect();
    for (lines, chars) in [duplicate_share(&lines), duplicate_share(&paragraphs)] {
        if lines > 0.3 || chars > 0.2 {
            return Some("gopher_duplicate_lines");
        }
    }
    for (n, limit) in [(2, 0.20), (3, 0.18), (4, 0.16)] {
        if gram_shares(&words, n).0 > limit {
            return Some("gopher_top_ngram");
        }
    }
    for (n, limit) in [(5, 0.15), (6, 0.14), (7, 0.13), (8, 0.12), (9, 0.11), (10, 0.10)] {
        if gram_shares(&words, n).1 > limit {
            return Some("gopher_duplicate_ngrams");
        }
    }
    None
}
