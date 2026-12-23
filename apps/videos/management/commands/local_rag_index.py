"""Caption and index a video's VGGT keyframes into the local pgvector index.

    python manage.py local_rag_index --account 2 --video 1

Runs in the foreground and prints progress. The chat also starts this in the background the
first time a video without an index is asked about while Azure search is unreachable.
"""

from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = "Caption a video's keyframes with the local vision model and index them in pgvector."

    def add_arguments(self, parser):
        parser.add_argument("--account", required=True)
        parser.add_argument("--video", required=True, type=int)

    def handle(self, *args, **opts):
        from core import local_rag
        from core.local_rag import indexer

        if not local_rag.enabled():
            raise CommandError("Local RAG is off: set DVSA_LOCAL_RAG=true and DVSA_PGVECTOR_URL.")

        def progress(done, total):
            if done == total or done % 10 == 0:
                self.stdout.write(f"captioned {done}/{total}")

        try:
            summary = indexer.index_video(opts["account"], opts["video"], progress=progress)
        except Exception as exc:  # noqa: BLE001
            raise CommandError(f"indexing failed: {exc}") from exc
        self.stdout.write(self.style.SUCCESS(f"indexed: {summary}"))
