//! Why do my scorer and tantivy disagree on "agreement"?

use lawsearch::analyze::{AnalyzeOptions, analyze};
use lawsearch::bm25::{Bm25Params, score};
use lawsearch::index::Index;

fn main() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../lawdoc/tests/fixtures/real_extraction.txt"
    ))
    .unwrap();
    let cleaned = lawdoc::clean(&raw, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let options = AnalyzeOptions::default();
    let index = Index::build(&doc, &options);

    println!("my node_count (nonzero length): {}", index.node_count());
    let with_text = doc.iter_nodes().filter(|n| !n.text.is_empty()).count();
    let non_def = doc
        .iter_nodes()
        .filter(|n| !n.text.is_empty() && n.node_type != lawdoc::NodeType::Definition)
        .count();
    println!("nodes with text: {with_text}   non-definition with text: {non_def}");
    println!("my avgdl: {:.3}\n", index.avgdl());

    let analysis = analyze("agreement", &options);
    let results = score(&index, &analysis, &options, &Bm25Params::default());
    println!("top 5 for \"agreement\" (mine):");
    for s in results.iter().take(5) {
        let node = doc.node(s.node).unwrap();
        let all_tokens = analyze(&node.text, &options).terms.len();
        let scoring = index.node_len(s.node);
        let tf = index
            .postings("agreement")
            .iter()
            .find(|p| p.node == s.node)
            .map_or(0, |p| p.term_frequency());
        println!(
            "  {} {:?} {:<10} tf={tf} scoring_len={scoring} all_tokens={all_tokens} score={:.4}",
            s.node,
            node.node_type,
            node.address.to_string(),
            s.score
        );
    }

    println!("\nnodes 3 and 38 side by side:");
    for id in [3usize, 38] {
        let node = doc.node(lawdoc::NodeId(id)).unwrap();
        let all_tokens = analyze(&node.text, &options).terms.len();
        let tf = index
            .postings("agreement")
            .iter()
            .find(|p| p.node == lawdoc::NodeId(id))
            .map_or(0, |p| p.term_frequency());
        println!(
            "  node-{id:04} {:?} {:<10} tf={tf} scoring_len={} all_tokens={all_tokens}",
            node.node_type,
            node.address.to_string(),
            index.node_len(lawdoc::NodeId(id))
        );
        println!(
            "    text: {:?}",
            node.text.chars().take(110).collect::<String>()
        );
    }
}
