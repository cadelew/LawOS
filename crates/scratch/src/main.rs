//! Throwaway exploration binary.
//!
//! Run with `cargo run -p scratch -- <file>`. Unwrap freely here — this crate
//! opts out of the workspace lints on purpose.

use lawdoc::{CleanOptions, NodeType, ParseOptions, clean, parse};

fn main() {
    let path = std::env::args().nth(1).expect("usage: scratch <file>");
    let raw = std::fs::read_to_string(&path).unwrap();

    let cleaned = clean(&raw, &CleanOptions::default());
    println!(
        "raw {} -> cleaned {} chars; removed {} lines, rejoined {} words",
        raw.len(),
        cleaned.text.len(),
        cleaned.removed.len(),
        cleaned.rejoined.len()
    );

    let doc = parse(&raw, &ParseOptions::default());
    let sections: Vec<_> = doc
        .iter_nodes()
        .filter(|n| n.node_type == NodeType::Section)
        .collect();
    let with_heading = sections.iter().filter(|n| n.heading.is_some()).count();
    let in_nodes: usize = doc.iter_nodes().map(|n| n.text.len()).sum();

    println!(
        "{} nodes, {}/{} sections have headings, {:.1}% of text in nodes",
        doc.nodes.len() - 1,
        with_heading,
        sections.len(),
        100.0 * in_nodes as f64 / cleaned.text.len() as f64
    );
    println!(
        "addresses: {:?}",
        doc.iter_nodes()
            .filter(|n| !n.address.is_root())
            .map(|n| n.address.to_string())
            .collect::<Vec<_>>()
    );
}
