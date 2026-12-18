// SPDX-License-Identifier: Apache-2.0
//! Bounded wikitext normalization. Skip nested templates and tables as
//! units, including newlines. Never expand templates or fetch links.

fn balanced(s: &str, open: &str, close: &str) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = open.len();
    while i < s.len() {
        if s.as_bytes()[i..].starts_with(open.as_bytes()) {
            depth += 1;
            i += open.len();
        } else if s.as_bytes()[i..].starts_with(close.as_bytes()) {
            depth -= 1;
            i += close.len();
            if depth == 0 {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

fn render(mut s: &str, out: &mut String, depth: u8) -> Option<()> {
    if depth > 16 {
        return None;
    }
    while !s.is_empty() {
        if s.starts_with("{{") || s.starts_with("{|") {
            let end = if s.starts_with("{{") {
                balanced(s, "{{", "}}")?
            } else {
                balanced(s, "{|", "|}")?
            };
            s = &s[end..];
            out.push(' ');
        } else if s.starts_with("[[") {
            let end = balanced(s, "[[", "]]")?;
            let link = &s[2..end - 2];
            let target = link.split('|').next()?.trim().trim_start_matches(':');
            let namespace = target.split_once(':').map(|(n, _)| n.trim().to_ascii_lowercase());
            if !matches!(namespace.as_deref(), Some("file" | "image" | "category")) {
                let label = link.split_once('|').map_or(target, |(_, label)| label);
                render(label, out, depth + 1)?;
            }
            s = &s[end..];
        } else if s.starts_with("[https://") || s.starts_with("[http://") {
            let end = s.find(']')?;
            if let Some((_, label)) = s[..end].split_once(char::is_whitespace) {
                render(label, out, depth + 1)?;
            }
            s = &s[end + 1..];
        } else if s.starts_with("<!--") {
            s = &s[s.find("-->")? + 3..];
        } else if s.starts_with('<')
            && s.as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_alphabetic() || *b == b'/')
        {
            let end = s.find('>')?;
            let tag = s[1..end].trim_end();
            let name = tag.split([' ', '/', '\t', '\n']).next()?.to_ascii_lowercase();
            s = &s[end + 1..];
            if matches!(
                name.as_str(),
                "ref" | "references" | "gallery" | "table" | "script" | "style" | "math"
            ) && !tag.ends_with('/')
            {
                let close = format!("</{name}>");
                let pos = s
                    .as_bytes()
                    .windows(close.len())
                    .position(|w| w.eq_ignore_ascii_case(close.as_bytes()))?;
                s = &s[pos + close.len()..];
            } else if name == "br" {
                out.push('\n');
            }
        } else if s.starts_with("''") {
            s = s.trim_start_matches('\'');
        } else if s.starts_with("&nbsp;") {
            out.push(' ');
            s = &s[6..];
        } else {
            let c = s.chars().next()?;
            out.push(c);
            s = &s[c.len_utf8()..];
        }
    }
    Some(())
}

pub(super) fn normalize(s: &str) -> Option<String> {
    let mut plain = String::with_capacity(s.len());
    render(s, &mut plain, 0)?;
    let mut out = String::new();
    let mut blank = false;
    for line in plain.lines() {
        let line = line.trim();
        let line = if line.starts_with("==") && line.ends_with("==") {
            line.trim_matches('=')
        } else {
            line.trim_start_matches(['#', '*', ';', ':'])
        };
        let mut words = line.split_whitespace();
        let Some(first) = words.next() else {
            blank = true;
            continue;
        };
        if !out.is_empty() {
            out.push_str(if blank { "\n\n" } else { "\n" });
        }
        blank = false;
        out.push_str(first);
        for word in words {
            out.push(' ');
            out.push_str(word);
        }
    }
    Some(out)
}
