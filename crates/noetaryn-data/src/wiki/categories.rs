// SPDX-License-Identifier: Apache-2.0
//! Category links of raw wikitext: the classification that Wikipedia's
//! editors assigned, which the normalized text leaves out. A link
//! `[[Category:Name|sort key]]` puts its page in a category, while
//! `[[:Category:Name]]` only links to it. Comments and `nowiki` spans hold no
//! links. Templates are never expanded, so the categories that templates add
//! are not seen.

use noetaryn_place::category_name;

use super::xml::Page;
use crate::source::Result;

/// What a page contributes to subject labels.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Categorized {
    /// An article and the categories it is in.
    Article { id: u64, categories: Vec<String> },
    /// A category page and its parent categories.
    Category { name: String, parents: Vec<String> },
    /// Any other page, or a redirect.
    Other,
}

const NAMESPACE: &str = "Category:";

fn find_ascii(haystack: &str, needle: &str) -> Option<usize> {
    haystack.as_bytes().windows(needle.len()).position(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

fn category(link: &str) -> Option<String> {
    let (namespace, name) = link.split('|').next()?.split_once(':')?;
    namespace.trim().eq_ignore_ascii_case("category").then(|| category_name(name)).flatten()
}

/// The categories a wikitext puts its page in, in order, each once.
pub(super) fn links(text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(['[', '<']) {
        rest = &rest[at..];
        if let Some(after) = rest.strip_prefix("<!--") {
            rest = after.find("-->").map_or("", |end| &after[end + 3..]);
        } else if rest.get(..8).is_some_and(|s| s.eq_ignore_ascii_case("<nowiki>")) {
            rest = find_ascii(&rest[8..], "</nowiki>").map_or("", |end| &rest[8 + end + 9..]);
        } else if let Some(after) = rest.strip_prefix("[[") {
            let Some(end) = after.find("]]") else { break };
            if let Some(nested) = after[..end].find("[[") {
                rest = &after[nested..];
                continue;
            }
            if let Some(name) = category(&after[..end]).filter(|n| !found.contains(n)) {
                found.push(name);
            }
            rest = &after[end + 2..];
        } else {
            rest = &rest[1..];
        }
    }
    found
}

/// The contribution of a page: articles and category pages that are not
/// redirects, with their category links.
pub(crate) fn categorized(id: u64, page: Page) -> Result<Categorized> {
    if page.is_redirect() {
        return Ok(Categorized::Other);
    }
    Ok(match page.namespace.trim() {
        "0" => Categorized::Article { id, categories: links(&page.text) },
        "14" => {
            let name = page.title.trim().strip_prefix(NAMESPACE).and_then(category_name);
            Categorized::Category { name: name.ok_or("a category page without a category title")?, parents: links(&page.text) }
        }
        _ => Categorized::Other,
    })
}
