"""
scripts/index_methodology.py — One-time indexer for methodology/teaching PDFs.

Run this whenever you add new PDFs to the methodology library.
The collection is global and persistent — it survives session resets.

Usage:
    # Index all PDFs from the default directory (./docs/methodology/):
    python scripts/index_methodology.py

    # Index from a custom directory:
    python scripts/index_methodology.py ./path/to/pdfs/

    # Index a single PDF file:
    python scripts/index_methodology.py ./communicative_language_teaching.pdf

The script is safe to re-run — it uses upsert, so re-indexing the same file
just overwrites the existing chunks without creating duplicates.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from infrastructure.files import _extract_pdf_text  # noqa: E402
from infrastructure.logger import setup_logging      # noqa: E402
from infrastructure.rag import RAGManager            # noqa: E402

setup_logging()


_DEFAULT_PDF_DIR = Path("./docs/methodology")


def _index_file(rag: RAGManager, pdf_path: Path) -> None:
    print(f"  → {pdf_path.name} ...", end=" ", flush=True)
    text = _extract_pdf_text(pdf_path.read_bytes())
    if not text:
        print("⚠️  sin texto extraíble (PDF escaneado o protegido)")
        return
    n = rag.add_methodology_pdf(content=text, filename=pdf_path.name)
    print(f"✅  {n} chunks indexados")


def main() -> None:
    rag = RAGManager(session_id="global-init")

    # Determine input path from CLI arg or default
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else _DEFAULT_PDF_DIR

    if target.is_file():
        if target.suffix.lower() != ".pdf":
            print(f"❌  El archivo '{target}' no es un PDF.")
            sys.exit(1)
        print(f"Indexando archivo: {target}")
        _index_file(rag, target)
    elif target.is_dir():
        pdfs = sorted(target.glob("*.pdf"))
        if not pdfs:
            print(f"⚠️  No se encontraron PDFs en '{target}'.")
            print(f"   Crea el directorio y añade los PDFs:\n   mkdir -p {target}")
            sys.exit(0)
        print(f"Indexando {len(pdfs)} PDF(s) desde '{target}':\n")
        for pdf_path in pdfs:
            _index_file(rag, pdf_path)
    else:
        print(f"❌  Ruta no encontrada: '{target}'")
        print(f"   Crea el directorio:\n   mkdir -p {_DEFAULT_PDF_DIR}")
        sys.exit(1)

    stats = rag.get_stats()
    print(f"\n✅ Librería de metodología: {stats['methodology_chunks']} chunks totales en ChromaDB.")


if __name__ == "__main__":
    main()
