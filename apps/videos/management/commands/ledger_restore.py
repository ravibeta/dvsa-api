"""Rebuild a video's database copies from its blob snapshots. For operators.

    python manage.py ledger_restore --account N --video N [--only tracks|zones|frame_docs]

Replaces the video's tracks and points, zones, pgvector keyframe documents and search index
documents with what its snapshots under ``{account}/images/{video}/`` hold. Running it twice gives
the same rows. A missing snapshot is reported and skipped; pgvector documents built with a different
embedding model than the server now uses are skipped too.
"""

from django.core.management.base import BaseCommand, CommandError

from apps.videos import snapshots
from apps.videos.models import VideoEntity


class Command(BaseCommand):
    help = "Rebuild a video's database copies from its blob snapshots."

    def add_arguments(self, parser):
        parser.add_argument("--account", required=True)
        parser.add_argument("--video", type=int, required=True)
        parser.add_argument("--only", choices=["tracks", "zones", "frame_docs"])

    def handle(self, *args, **opts):
        if not VideoEntity.objects.filter(pk=opts["video"], account_id=str(opts["account"])).exists():
            raise CommandError("no such video for that account")
        result = snapshots.restore(opts["account"], opts["video"], only=opts.get("only"))
        for name, outcome in result.items():
            self.stdout.write(f"{name}: {outcome}")
