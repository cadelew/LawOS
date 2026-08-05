//! Typed edges: what a clause needs in order to mean what it says.

use lawdoc::graph::{Edge, EdgeKind, LegalGraph, Target};
use lawdoc::{CleanOptions, LawDocument, NodeId};

const REAL: &str = include_str!("fixtures/real_extraction.txt");

fn build(raw: &str) -> (LawDocument, LegalGraph) {
    let cleaned = lawdoc::clean(raw, &CleanOptions::default());
    let doc = lawdoc::parse_cleaned(&cleaned);
    let graph = LegalGraph::build(&doc);
    (doc, graph)
}

fn edges_of(graph: &LegalGraph, from: NodeId, kind: EdgeKind) -> Vec<&Edge> {
    graph
        .from(from)
        .filter(|edge| edge.kind == kind)
        .collect::<Vec<_>>()
}

/// A citation to a section that does not exist must survive as an unresolved
/// edge.
///
/// Template drafting leaves these everywhere: a clause is copied between
/// agreements and its cross-reference is never renumbered. Dropping the edge
/// turns a hole in the evidence into silence, and the answer then looks complete
/// when a provision that governs it was never found.
#[test]
fn a_reference_to_a_missing_section_is_unresolved_not_dropped() {
    let source = "\
1.
SCOPE
1.1
Delivery. The Seller shall deliver as set forth in Section 15.3 below.
1.2
Payment. Payment terms are stated in Section 1.1.
";
    let (doc, graph) = build(source);

    let from = doc.by_address("1.1").expect("1.1 parsed").id;
    let references = edges_of(&graph, from, EdgeKind::References);
    assert_eq!(references.len(), 1, "expected one citation from 1.1");
    assert_eq!(
        references[0].to,
        Target::Unresolved("15.3".to_string()),
        "a citation to a section the document lacks must say so",
    );

    // And the resolvable one in the sibling still resolves.
    let from = doc.by_address("1.2").expect("1.2 parsed").id;
    let resolved = edges_of(&graph, from, EdgeKind::References);
    assert_eq!(resolved.len(), 1);
    assert_eq!(
        resolved[0].to.resolved(),
        doc.by_address("1.1").map(|n| n.id)
    );

    assert_eq!(graph.unresolved().count(), 1);
}

/// A citation whose written form matches two provisions must report both.
///
/// Unit 5 established that `(i)` is genuinely both the ninth letter and the first
/// roman numeral. The tree can settle it from sibling context; a citation in body
/// text cannot, and picking whichever reading was tried first is wrong about half
/// the time and silent every time.
///
/// Built by hand rather than parsed, because a document containing both readings
/// under one parent is precisely what the tree builder is designed to prevent —
/// the resolution logic still has to handle it, since the two nodes can arrive
/// from different parses of an amended document set.
#[test]
fn an_ambiguous_reference_reports_every_reading() {
    use lawdoc::{AddressPart, DocumentNode, LegalAddress, NodeType};

    let make = |id: usize, address: LegalAddress, text: &str| DocumentNode {
        id: NodeId(id),
        node_type: NodeType::Subsection,
        address,
        parent: Some(NodeId(0)),
        children: Vec::new(),
        heading: None,
        text: text.to_string(),
        span: (0, 0),
        source: vec![(0, 0)],
        defined_term: None,
    };

    let root = DocumentNode {
        id: NodeId(0),
        node_type: NodeType::Root,
        address: LegalAddress::root(),
        parent: None,
        children: vec![NodeId(1), NodeId(2), NodeId(3)],
        heading: None,
        text: String::new(),
        span: (0, 0),
        source: Vec::new(),
        defined_term: None,
    };

    // `1(i)` read as the ninth letter, and as roman one.
    let as_letter = LegalAddress::new(vec![AddressPart::Number(1), AddressPart::Alpha(9)]);
    let as_roman = LegalAddress::new(vec![AddressPart::Number(1), AddressPart::Roman(1)]);
    assert_ne!(as_letter, as_roman);

    let doc = LawDocument::new(vec![
        root,
        make(1, as_letter, "the ninth lettered item"),
        make(2, as_roman, "the first roman item"),
        make(
            3,
            LegalAddress::new(vec![AddressPart::Number(2)]),
            "This is governed by Section 1(i) above.",
        ),
    ]);

    let graph = LegalGraph::build(&doc);
    let references = edges_of(&graph, NodeId(3), EdgeKind::References);
    assert_eq!(references.len(), 1, "expected the citation to be found");
    match &references[0].to {
        Target::Ambiguous(nodes) => {
            assert_eq!(nodes, &vec![NodeId(1), NodeId(2)]);
        }
        other => panic!("expected Ambiguous, got {other:?}"),
    }
    assert!(references[0].to.needs_review());
    assert_eq!(references[0].to.resolved(), None, "must not pick one");
}

/// `Third Party` must not resolve to the definition of `Party`.
///
/// The classic maximal-munch bug. Both are defined terms with different
/// meanings, and matching the shorter one produces a package that looks complete
/// while carrying the wrong definition.
#[test]
fn the_longest_defined_term_wins() {
    let source = "\
1.
DEFINITIONS
1.1
\"Party\" means a signatory to this Agreement.
1.2
\"Third Party\" means any person who is not a Party.
2.
SCOPE
2.1
Disclosure. No Third Party may receive Confidential Information.
";
    let (doc, graph) = build(source);

    let party = doc.definition("Party").expect("Party defined").id;
    let third_party = doc
        .definition("Third Party")
        .expect("Third Party defined")
        .id;
    assert_ne!(party, third_party);

    let from = doc.by_address("2.1").expect("2.1 parsed").id;
    let uses: Vec<NodeId> = edges_of(&graph, from, EdgeKind::UsesDefinition)
        .iter()
        .filter_map(|edge| edge.to.resolved())
        .collect();

    assert!(
        uses.contains(&third_party),
        "the longer term must be the one resolved",
    );
    assert!(
        !uses.contains(&party),
        "`Third Party` must not also register as a use of `Party`",
    );
}

/// A term used before its definition appears must still resolve.
///
/// Definitions articles usually come first, but not always, and a schedule can
/// define a term used in the body. Resolution therefore has to run over a
/// complete term table rather than whatever has been seen so far.
#[test]
fn a_term_used_before_it_is_defined_still_resolves() {
    let source = "\
1.
GRANT
1.1
Licence. The Licensor grants rights in the Permitted Territory.
2.
DEFINITIONS
2.1
\"Permitted Territory\" means the United Kingdom.
";
    let (doc, graph) = build(source);

    let definition = doc
        .definition("Permitted Territory")
        .expect("term defined")
        .id;
    let from = doc.by_address("1.1").expect("1.1 parsed").id;
    let uses: Vec<NodeId> = edges_of(&graph, from, EdgeKind::UsesDefinition)
        .iter()
        .filter_map(|edge| edge.to.resolved())
        .collect();

    assert!(uses.contains(&definition), "got {uses:?}");
}

/// Lowercase use of a word that happens to be a defined term is not a use.
///
/// Contracts define `Person`, `Control`, `Interest`, and `Note`. Every one is
/// also an ordinary English word appearing constantly. Counting lowercase
/// occurrences would pull every definition in the agreement into every package.
#[test]
fn lowercase_usage_creates_no_definition_edge() {
    let source = "\
1.
DEFINITIONS
1.1
\"Person\" means any individual or entity.
2.
SCOPE
2.1
Care. Each person shall take care of any interest in the property.
2.2
Transfer. No Person may transfer without consent.
";
    let (doc, graph) = build(source);
    let definition = doc.definition("Person").expect("Person defined").id;

    let lowercase = doc.by_address("2.1").expect("2.1 parsed").id;
    let uses: Vec<NodeId> = edges_of(&graph, lowercase, EdgeKind::UsesDefinition)
        .iter()
        .filter_map(|edge| edge.to.resolved())
        .collect();
    assert!(
        !uses.contains(&definition),
        "lowercase `person` must not count as a use",
    );

    let capitalized = doc.by_address("2.2").expect("2.2 parsed").id;
    let uses: Vec<NodeId> = edges_of(&graph, capitalized, EdgeKind::UsesDefinition)
        .iter()
        .filter_map(|edge| edge.to.resolved())
        .collect();
    assert!(uses.contains(&definition), "capitalized `Person` is a use");
}

/// `Notwithstanding the foregoing` anchors to the previous sibling.
#[test]
fn notwithstanding_the_foregoing_anchors_to_the_previous_sibling() {
    let source = "\
1.
ASSIGNMENT
1.1
General. Neither party may assign this Agreement.
1.2
Exception. Notwithstanding the foregoing, either party may assign to an Affiliate.
";
    let (doc, graph) = build(source);

    let general = doc.by_address("1.1").expect("1.1 parsed").id;
    let exception = doc.by_address("1.2").expect("1.2 parsed").id;

    let qualifies = edges_of(&graph, exception, EdgeKind::ExceptionTo);
    assert_eq!(qualifies.len(), 1, "expected one exception edge");
    assert_eq!(qualifies[0].to.resolved(), Some(general));
}

/// The same phrase opening the *first* child has no previous sibling.
///
/// The boundary that turns a reasonable rule into a panic or an off-by-one. The
/// rule it reverses is the parent's, so the anchor has to fall back rather than
/// index past the start of the list.
#[test]
fn notwithstanding_in_a_first_child_anchors_to_the_parent() {
    let source = "\
1.
ASSIGNMENT
1.1
General. Neither party may assign this Agreement without consent.
(a)
Notwithstanding the foregoing, assignment to an Affiliate is permitted.
(b)
Any other assignment is void.
";
    let (doc, graph) = build(source);

    let parent = doc.by_address("1.1").expect("1.1 parsed").id;
    let first_child = doc.by_address("1.1(a)").expect("1.1(a) parsed").id;
    assert_eq!(
        doc.node(parent).map(|n| n.children.first().copied()),
        Some(Some(first_child)),
        "the fixture must actually put the phrase in the first child",
    );

    let qualifies = edges_of(&graph, first_child, EdgeKind::ExceptionTo);
    assert_eq!(qualifies.len(), 1);
    assert_eq!(
        qualifies[0].to.resolved(),
        Some(parent),
        "with no previous sibling the rule reversed is the parent's",
    );
}

/// Building the graph twice must produce identical edges in identical order.
///
/// Expansion walks edges in emission order, so an unstable order makes evidence
/// packages differ between runs on the same document — and every downstream
/// latency and recall measurement irreproducible.
#[test]
fn graph_construction_is_deterministic() {
    let (_, first) = build(REAL);
    let (_, second) = build(REAL);
    assert_eq!(first.edges(), second.edges());
    assert!(
        first.edges().len() > 100,
        "expected a substantial graph, got {}",
        first.edges().len(),
    );
}

/// Structural edges must agree with the tree they were derived from.
#[test]
fn structural_edges_match_the_tree() {
    let (doc, graph) = build(REAL);
    for node in doc.iter_nodes() {
        let parents: Vec<NodeId> = edges_of(&graph, node.id, EdgeKind::ChildOf)
            .iter()
            .filter_map(|edge| edge.to.resolved())
            .collect();
        match node.parent {
            Some(parent) => assert_eq!(parents, vec![parent], "{}", node.id),
            None => assert!(parents.is_empty()),
        }

        let children: Vec<NodeId> = edges_of(&graph, node.id, EdgeKind::ParentOf)
            .iter()
            .filter_map(|edge| edge.to.resolved())
            .collect();
        assert_eq!(children, node.children, "{}", node.id);
    }
}

/// No edge may point outside the document it was built from.
#[test]
fn every_resolved_edge_names_a_real_node() {
    let (doc, graph) = build(REAL);
    for edge in graph.edges() {
        assert!(doc.node(edge.from).is_some(), "{edge:?}");
        match &edge.to {
            Target::Node(id) => assert!(doc.node(*id).is_some(), "{edge:?}"),
            Target::Ambiguous(ids) => {
                assert!(ids.len() > 1, "ambiguous with one reading: {edge:?}");
                for id in ids {
                    assert!(doc.node(*id).is_some(), "{edge:?}");
                }
            }
            Target::Unresolved(text) => assert!(!text.is_empty(), "{edge:?}"),
        }
    }
}

/// A number in prose must not be read as a citation.
///
/// The Unit 5 reality check found `1.5 million in damages` at the start of a
/// line, indistinguishable from section 1.5 without the surrounding word. The
/// same trap applies to references: citations are keyword-anchored for exactly
/// this reason.
#[test]
fn quantities_in_prose_are_not_citations() {
    let source = "\
1.
DAMAGES
1.1
Cap. Liability shall not exceed 1.1 million dollars in aggregate.
1.2
Interest. Interest accrues at 1.5 percent per month.
";
    let (doc, graph) = build(source);
    for address in ["1.1", "1.2"] {
        let from = doc.by_address(address).expect("parsed").id;
        let references = edges_of(&graph, from, EdgeKind::References);
        assert!(
            references.is_empty(),
            "{address} produced spurious citations: {references:?}",
        );
    }
}
