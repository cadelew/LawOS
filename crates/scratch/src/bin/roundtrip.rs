//! Which printed legal addresses cannot be parsed back into their own node?
//!
//! `lawevidence::verify` resolves a model's citation through
//! `LawDocument::by_address`. Any provision whose printed address does not
//! resolve back to itself is uncitable: a correct answer naming it is rejected as
//! `Verdict::UnknownSection`.
//!
//! Found while building SFT targets in `lawos-cli export-sft`, where 353 of 389
//! rejected citations were `UnknownSection`. Delete this once the address
//! vocabulary round-trips.

use std::collections::BTreeMap;

fn main() {
    let dir = std::path::Path::new("artifacts/corpus/CUAD_v1/full_contract_txt");
    let (mut empty, mut duplicate, mut resolves_elsewhere, mut unparsed) = (0, 0, 0, 0);
    let mut total = 0usize;
    let mut examples: BTreeMap<&str, Vec<String>> = BTreeMap::new();

    for entry in std::fs::read_dir(dir).unwrap().flatten().take(60) {
        let Ok(raw) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let cleaned = lawdoc::clean(&raw, &lawdoc::CleanOptions::default());
        let doc = lawdoc::parse_cleaned(&cleaned);

        let mut printed_counts: BTreeMap<String, usize> = BTreeMap::new();
        for node in doc.iter_nodes() {
            *printed_counts.entry(node.address.to_string()).or_default() += 1;
        }

        for node in doc.iter_nodes() {
            let printed = node.address.to_string();
            total += 1;
            if doc.by_address(&printed).map(|n| n.id) == Some(node.id) {
                continue;
            }
            let kind = if printed.is_empty() {
                empty += 1;
                "empty address"
            } else if printed_counts[&printed] > 1 {
                duplicate += 1;
                "duplicate within document"
            } else if doc.by_address(&printed).is_some() {
                resolves_elsewhere += 1;
                "resolves to a different node"
            } else {
                unparsed += 1;
                "does not parse at all"
            };
            let seen = examples.entry(kind).or_default();
            if seen.len() < 6 {
                seen.push(printed);
            }
        }
    }

    println!("nodes {total}");
    println!("  empty address                {empty}");
    println!("  duplicate within document    {duplicate}");
    println!("  resolves to a different node {resolves_elsewhere}");
    println!("  does not parse at all        {unparsed}");
    for (kind, seen) in &examples {
        println!("\n{kind}:\n  {seen:?}");
    }
}
