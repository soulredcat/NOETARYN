// SPDX-License-Identifier: Apache-2.0
//! Parse whole pages from a bounded multistream range. Match page IDs in
//! index order and never confuse revision or contributor IDs with page IDs.

use quick_xml::{events::Event, Reader};

use super::markup::normalize;
use noetaryn_text::Body;

use crate::quality::Item;
use crate::source::Result;

#[derive(Default)]
struct Page {
    id: String,
    namespace: String,
    text: String,
    redirect: bool,
}

impl Page {
    fn field(&mut self, path: &[Vec<u8>]) -> Option<&mut String> {
        if path.len() < 3 || path[1] != b"page" {
            return None;
        }
        match (path.len(), path[2].as_slice()) {
            (3, b"id") => Some(&mut self.id),
            (3, b"ns") => Some(&mut self.namespace),
            (4, b"revision") if path[3] == b"text" => Some(&mut self.text),
            _ => None,
        }
    }

    fn finish(self, expected: Option<&u64>) -> Result<Item> {
        let id = self.id.trim().parse::<u64>()?;
        if expected != Some(&id) {
            return Err("page IDs do not match the multistream index".into());
        }
        let key = id.to_string();
        Ok(if self.namespace.trim() != "0" {
            Item::reject(key, "namespace")
        } else if self.redirect
            || self
                .text
                .trim_start()
                .get(..9)
                .is_some_and(|s| s.eq_ignore_ascii_case("#redirect"))
        {
            Item::reject(key, "redirect")
        } else if let Some(text) = normalize(&self.text) {
            Item::prepare(key, Body::Article { text })
        } else {
            Item::reject(key, "markup")
        })
    }
}

pub(super) fn pages(bytes: &[u8], ids: &[u64]) -> Result<Vec<Item>> {
    let mut reader = Reader::from_reader(bytes);
    reader.config_mut().expand_empty_elements = true;
    let mut path = Vec::<Vec<u8>>::new();
    let mut page = Page::default();
    let mut items = vec![];
    let mut root = false;
    loop {
        match reader.read_event()? {
            Event::Start(e) => {
                let name = e.name();
                if path.is_empty() {
                    if root || name.as_ref() != b"mediawiki" {
                        return Err("expected one mediawiki root".into());
                    }
                    root = true;
                }
                if path.len() == 64 || name.as_ref().len() > 256 {
                    return Err("XML structure exceeds limits".into());
                }
                if path.len() == 2 && path[1] == b"page" && name.as_ref() == b"redirect" {
                    page.redirect = true;
                }
                path.push(name.as_ref().to_vec());
            }
            Event::End(_) => {
                if path.len() == 2 && path[1] == b"page" {
                    items.push(std::mem::take(&mut page).finish(ids.get(items.len()))?);
                }
                path.pop();
            }
            Event::Text(t) => {
                if let Some(field) = page.field(&path) {
                    field.push_str(&t.decode()?);
                } else if path.is_empty() && !t.decode()?.trim().is_empty() {
                    return Err("text outside mediawiki root".into());
                }
            }
            Event::CData(t) => {
                if let Some(field) = page.field(&path) {
                    field.push_str(&t.decode()?);
                }
            }
            Event::GeneralRef(r) => {
                let c = match r.resolve_char_ref()? {
                    Some(c) => c,
                    None => match r.as_ref() {
                        b"amp" => '&',
                        b"lt" => '<',
                        b"gt" => '>',
                        b"quot" => '"',
                        b"apos" => '\'',
                        _ => return Err("XML entity refused".into()),
                    },
                };
                if let Some(field) = page.field(&path) {
                    field.push(c);
                }
            }
            Event::DocType(_) => return Err("XML DTD refused".into()),
            Event::Eof => break,
            _ => {}
        }
    }
    if !root || !path.is_empty() || items.len() != ids.len() {
        return Err("truncated XML or missing indexed pages".into());
    }
    Ok(items)
}
