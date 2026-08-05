#!/usr/bin/env python3
"""Extract text from a contract PDF, the way a real pipeline would.

PyMuPDF rather than Docling or Marker, deliberately. Those are layout-aware and
*reduce* the damage; PyMuPDF gives raw reading order straight off the page, which
is the harsher and more honest input for testing structure recovery. If the
parser survives this, a better extractor can only help.

Nothing here cleans the output. Page furniture, hyphenation, and broken reading
order are exactly what `lawdoc::clean` and `lawdoc::parse` are supposed to
handle, so passing them a pre-tidied file would test nothing.

Usage:
    ./.venv/bin/python scripts/extract-pdf.py input.pdf > output.txt
"""

import sys

import fitz


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        raise SystemExit(2)

    doc = fitz.open(sys.argv[1])
    out = []
    for page in doc:
        # "text" mode uses the PDF's own content-stream order. That order is
        # frequently not reading order — which is the point.
        out.append(page.get_text("text"))

    sys.stdout.write("\n".join(out))
    print(
        f"[{doc.page_count} pages, {sum(len(p) for p in out)} chars]",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
