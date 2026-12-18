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

#[test]
fn multistream_header_and_footer_can_be_separate_unindexed_streams() {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let compress = |text: &str| {
        let mut child = Command::new("/usr/bin/bzip2").arg("-c").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        output.stdout
    };
    let header = compress("<mediawiki><siteinfo><sitename>Fixture</sitename></siteinfo>");
    let one = compress("<page><ns>0</ns><id>7</id><revision><text>The first page.</text></revision></page>");
    let two = compress("<page><ns>0</ns><id>8</id><revision><text>The second page.</text></revision></page>");
    let footer = compress("</mediawiki>");
    let index = format!("{}:7:First\n{}:8:Second\n", header.len(), header.len() + one.len());
    let bytes = [header, one, two, footer].concat();
    let len = bytes.len() as u64;
    let mut budget = 1 << 20;
    let mut ids = Vec::new();
    read(&mut Cursor::new(bytes), len, Box::new(Cursor::new(compress(&index))), &mut budget, |item| {
        ids.push(item.key);
        Ok(())
    }).unwrap();
    assert_eq!(ids, ["7", "8"]);
}
