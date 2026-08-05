//! Why does Change Of Control score 0.034?

use lawdoc::{CleanOptions, LegalGraph};
use lawevidence::AnswerOptions;
use lawprompt::PromptCompiler;
use lawsearch::Index;
use lawsearch::analyze::AnalyzeOptions;
use lawtoken::LawTokenizer;

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let labels: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{root}/artifacts/corpus/cuad-labels.json")).unwrap(),
    )
    .unwrap();

    let compiler = PromptCompiler::new(
        LawTokenizer::load(format!("{root}/artifacts/tokenizer/qwen3-8b/tokenizer.json").as_ref())
            .unwrap(),
    )
    .unwrap();
    let opts = AnalyzeOptions::default();

    let mut shown = 0;
    for doc in labels["documents"].as_array().unwrap() {
        let title = doc["title"].as_str().unwrap();
        let Some(cat) = doc["categories"].get("Change Of Control") else {
            continue;
        };
        let spans = cat["spans"].as_array().unwrap();
        if spans.is_empty() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(format!(
            "{root}/artifacts/corpus/CUAD_v1/full_contract_txt/{title}.txt"
        )) else {
            continue;
        };
        let question = cat["question"].as_str().unwrap();

        let cleaned = lawdoc::clean(&raw, &CleanOptions::default());
        let document = lawdoc::parse_cleaned(&cleaned);
        let graph = LegalGraph::build(&document);
        let index = Index::build(&document, &opts);
        let answered = lawevidence::answer(
            &document,
            &graph,
            &index,
            question,
            &compiler,
            &AnswerOptions::default(),
        )
        .unwrap();

        println!("=== {}", &title[..title.len().min(60)]);
        println!("  nodes parsed: {}", document.iter_nodes().count());
        for s in spans.iter().take(2) {
            let (a, b) = (
                s[0].as_u64().unwrap() as usize,
                s[1].as_u64().unwrap() as usize,
            );
            println!("  LABEL {a}..{b}: {:?}", &raw[a..b.min(a + 90)]);
        }
        println!("  retrieved {} nodes:", answered.package.included().count());
        for id in answered.package.included().take(6) {
            let n = document.node(id).unwrap();
            let (a, b) = cleaned.raw_span(n.span);
            println!(
                "    {:<10} raw {a}..{b}  {:?}",
                n.address.to_string(),
                n.text.chars().take(60).collect::<String>()
            );
        }
        shown += 1;
        if shown >= 3 {
            break;
        }
    }
}
