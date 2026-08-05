//! Does `node.text` equal `cleaned[node.span.0..node.span.1]`?
//!
//! Unit 6 wants to record a byte span for every indexed term. The obvious way is
//! to analyze `node.text` and add `node.span.0` to each offset. That only works
//! if node text is a verbatim slice of the cleaned source.

fn main() {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../lawdoc/tests/fixtures/real_extraction.txt"
    ))
    .unwrap();

    let cleaned = lawdoc::clean(&raw, &lawdoc::CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);

    let mut exact = 0;
    let mut differ = 0;
    let mut worst: Option<(String, usize, String, String)> = None;

    for node in doc.iter_nodes() {
        if node.text.is_empty() {
            continue;
        }
        let slice = &cleaned.text[node.span.0..node.span.1];
        if slice == node.text {
            exact += 1;
        } else {
            differ += 1;
            let drift = slice.len().abs_diff(node.text.len());
            if worst.as_ref().is_none_or(|w| drift > w.1) {
                worst = Some((
                    node.address.to_string(),
                    drift,
                    node.text.chars().take(90).collect(),
                    slice.chars().take(90).collect(),
                ));
            }
        }
    }

    println!("nodes with text: {}", exact + differ);
    println!("  text == source slice: {exact}");
    println!("  text != source slice: {differ}");

    // How badly does the span under-cover the text it is supposed to locate?
    let mut shorter = 0;
    let mut whitespace_only = 0;
    for node in doc.iter_nodes() {
        if node.text.is_empty() {
            continue;
        }
        let span_len = node.span.1 - node.span.0;
        if span_len < node.text.len() {
            shorter += 1;
        }
        // A span covering only the heading line contains none of the body.
        let slice = &cleaned.text[node.span.0..node.span.1];
        if !node.text.is_empty()
            && !slice.contains(node.text.split_whitespace().next().unwrap_or(""))
        {
            whitespace_only += 1;
        }
    }
    println!("  span shorter than text: {shorter}");
    println!("  span missing the text's first word: {whitespace_only}");

    println!("\n--- nodes whose span does not cover their text ---");
    for node in doc.iter_nodes() {
        if node.text.is_empty() {
            continue;
        }
        let slice = &cleaned.text[node.span.0..node.span.1];
        let first = node.text.split_whitespace().next().unwrap_or("");
        if slice.contains(first) {
            continue;
        }
        println!(
            "{:>10}  {:?}  span={:?} len={}  slice={:?}  text_len={}  heading={:?}",
            node.address.to_string(),
            node.node_type,
            node.span,
            node.span.1 - node.span.0,
            slice,
            node.text.len(),
            node.heading
        );
    }

    if let Some((addr, drift, text, slice)) = worst {
        println!("\nworst drift: {drift} bytes at {addr}");
        println!("  node.text : {text:?}");
        println!("  src slice : {slice:?}");
    }
}
