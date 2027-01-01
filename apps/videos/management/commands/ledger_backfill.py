"""Fill the artifact ledger for existing videos from their blob folders, rows and frame documents.

    python manage.py ledger_backfill [--account N] [--video N]

A video whose source file is definitely gone (blob not found, never an auth or network error) is
deleted, because a video id can't stay active without its file.
"""

from django.core.management.base import BaseCommand

from apps.videos import ledger
from apps.videos.models import VideoEntity


class Command(BaseCommand):
    help = "Fill the artifact ledger for existing videos."

    def add_arguments(self, parser):
        parser.add_argument("--account", help="only this account id")
        parser.add_argument("--video", type=int, help="only this video id")

    def handle(self, *args, **opts):
        from core.azure.config import AzureEnvironmentConfig

        config = AzureEnvironmentConfig.from_settings()
        videos = VideoEntity.objects.all().order_by("pk")
        if opts.get("account"):
            videos = videos.filter(account_id=str(opts["account"]))
        if opts.get("video"):
            videos = videos.filter(pk=opts["video"])
        for entity in videos:
            try:
                self.stdout.write(str(ledger.backfill(config, entity)))
            except Exception as exc:  # noqa: BLE001 - one video's failure doesn't stop the rest
                self.stderr.write(f"video {entity.pk}: {type(exc).__name__}: {exc}")
