// SPDX-License-Identifier: Apache-2.0
//! Pre-split rule `noetaryn-split/1`: the text is cut into chunks, and merges
//! never cross a chunk boundary. Concatenating the chunks gives the text back.
//!
//! * Every digit is a chunk of its own, so numbers stay digit by digit as in
//!   the reasoning families (G1b, R2: arithmetic over single digits).
//! * A run of letters is a chunk. It takes one preceding space with it, and
//!   an apostrophe that starts it (`don't` gives `don` and `'t`).
//! * A run of other characters (punctuation, symbols) is a chunk, and takes
//!   one preceding space with it.
//! * A run of whitespace is a chunk, except for a final space that a
//!   following letter or symbol takes.
//! * A chunk longer than [`MAX_CHUNK_BYTES`] is cut at character boundaries,
//!   which bounds the cost of encoding any input.

/// Longest chunk, in bytes.
pub const MAX_CHUNK_BYTES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

fn is_apostrophe(c: char) -> bool {
    c == '\'' || c == '\u{2019}'
}

/// Calls `f` with every chunk of `text`, in order.
pub fn chunks(text: &str, mut f: impl FnMut(&str)) {
    let mut emit = |chunk: &str| {
        let mut rest = chunk;
        while rest.len() > MAX_CHUNK_BYTES {
            let mut cut = MAX_CHUNK_BYTES;
            while !rest.is_char_boundary(cut) {
                cut -= 1;
            }
            f(&rest[..cut]);
            rest = &rest[cut..];
        }
        f(rest);
    };
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map(|&(_, c)| c);
    let offset = |i: usize| chars.get(i).map_or(text.len(), |&(o, _)| o);
    // A word or symbol run starting at `i`; returns the index after it.
    let run = |mut i: usize| -> usize {
        let Some(c) = at(i) else { return i };
        let starts_word = class(c) == Class::Letter || (is_apostrophe(c) && at(i + 1).is_some_and(|n| class(n) == Class::Letter));
        let target = if starts_word { Class::Letter } else { class(c) };
        i += 1;
        while at(i).is_some_and(|n| class(n) == target) {
            i += 1;
        }
        i
    };
    let takes_space = |i: usize| at(i).is_some_and(|c| matches!(class(c), Class::Letter | Class::Other));
    let mut i = 0;
    while let Some(c) = at(i) {
        let start = i;
        i = match class(c) {
            Class::Digit => i + 1,
            Class::Letter | Class::Other => run(i),
            Class::Space if c == ' ' && takes_space(i + 1) => run(i + 1),
            Class::Space => {
                let mut end = i + 1;
                while at(end).is_some_and(|n| class(n) == Class::Space) {
                    end += 1;
                }
                if end - i >= 2 && at(end - 1) == Some(' ') && takes_space(end) {
                    end - 1
                } else {
                    end
                }
            }
        };
        emit(&text[offset(start)..offset(i)]);
    }
}
