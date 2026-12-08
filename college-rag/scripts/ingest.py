"""python scripts/ingest.py [--recreate]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.database.repository import Repository  # noqa: E402
from app.errors import AppError  # noqa: E402
from app.ingestion.pipeline import ingest_directory  # noqa: E402
from app.logging_config import setup_logging  # noqa: E402
from app.services.chat_service import build_components  # noqa: E402


def main(recreate: bool = False) -> int:
    s = get_settings()
    setup_logging(s.log_level)
    store, embedder, bm25, _, _ = build_components(s)
    try:
        stats = ingest_directory(s, store, embedder, bm25, Repository(s.db_path),
                                 s.root / "data" / "documents", s.root / "data" / "sources.json", recreate)
    except AppError as exc:
        print("Ошибка:", exc.user_message)
        return 1
    print(f"Проиндексировано файлов: {stats['files']}, chunks: {stats['chunks']}")
    for item in stats["skipped"] + stats["errors"]:
        print(" -", item)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="пересоздать коллекцию")
    sys.exit(main(ap.parse_args().recreate))
