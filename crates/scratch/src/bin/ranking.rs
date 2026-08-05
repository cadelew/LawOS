//! Why does the definitions article win?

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

    println!("nodes indexed: {}", index.node_count());
    println!("avgdl: {:.2}\n", index.avgdl());

    for query in ["Assigned Copyrights", "assignment", "Know-How"] {
        println!("=== {query:?}");
        let analysis = analyze(query, &options);
        let params = Bm25Params::default();
        let results = score(&index, &analysis, &options, &params);
        let best_def = results
            .iter()
            .find(|s| doc.node(s.node).unwrap().node_type == lawdoc::NodeType::Definition);
        let best_other = results
            .iter()
            .find(|s| doc.node(s.node).unwrap().node_type != lawdoc::NodeType::Definition);
        for (label, hit) in [("definition", best_def), ("operative ", best_other)] {
            match hit {
                Some(s) => {
                    let node = doc.node(s.node).unwrap();
                    let rank = results.iter().position(|r| r.node == s.node).unwrap();
                    println!(
                        "  best {label}: {:?} {} rank={rank} len={} score={:.3}",
                        node.node_type,
                        node.address,
                        index.node_len(s.node),
                        s.score
                    );
                }
                None => println!("  best {label}: none"),
            }
        }
        if let (Some(d), Some(o)) = (best_def, best_other) {
            println!("  ratio operative/definition = {:.3}", o.score / d.score);
        }
        println!();
    }
}
