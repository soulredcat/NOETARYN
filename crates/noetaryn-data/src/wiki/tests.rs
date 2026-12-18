// SPDX-License-Identifier: Apache-2.0
//! Wikipedia markup, parser and index rejection tests.

use super::{markup::normalize, read, xml::pages};
use std::io::Cursor;

#[test]
fn markup_keeps_labels_paragraphs_and_lists() {
    let text = "== Light ==\n{{box|{{inner}}}}\n\nThe '''visible''' [[Light|spectrum]] is here.<ref name='a'>citation</ref>\n\n* [[Air]] and [https://invalid.test sunlight]\n{| class=x\n| secret\n|}\n[[File:X|thumb|[[caption]]]] [[Category:Y]]";
    let want = "Light\n\nThe visible spectrum is here.\n\nAir and sunlight";
    assert_eq!(normalize(text).as_deref(), Some(want));
    assert!(normalize("bad {{template").is_none());
    assert!(normalize("bad <ref> citation").is_none());
    assert_eq!(normalize("a<ref name='x'/> b<!-- comment -->.").unwrap(), "a b.");
}

#[test]
fn reject_bad_xml_unsafe_entities_and_wrong_ids() {
    let valid = "<mediawiki><page><ns>0</ns><id>5</id><revision><id>6</id><text>Text &amp; &#65;</text></revision></page></mediawiki>";
    assert!(pages(valid.as_bytes(), &[5]).is_ok());
    assert!(pages(valid.as_bytes(), &[6]).is_err());
    assert!(pages(valid.as_bytes(), &[5, 6]).is_err());
    assert!(pages(valid.replace("</page>", "").as_bytes(), &[5]).is_err());
    assert!(pages(valid.replace("&amp;", "&external;").as_bytes(), &[5]).is_err());
    assert!(pages(format!("<!DOCTYPE mediawiki>{valid}").as_bytes(), &[5]).is_err());
}

#[test]
fn refuse_bad_index_or_compressed_input() {
    for index in ["", "5:1:x\n2:2:y", "8:2:x", "0:1:a", "invalid"] {
        let mut input = Cursor::new(b"garbage");
        let mut budget = 1000;
        let idx = Box::new(Cursor::new(index.as_bytes()));
        assert!(read(&mut input, 7, idx, &mut budget, |_| Ok(())).is_err());
    }
}
