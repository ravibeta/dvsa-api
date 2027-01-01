"""Delete a video id and everything it has, or retry unfinished deletes. For operators.

    python manage.py ledger_purge --account N --video N
    python manage.py ledger_purge --pending

Runs one pass in the foreground and prints what each step did. There is no dry run.
"""

from django.core.management.base import BaseCommand, CommandError

from apps.videos import ledger
from apps.videos.models import VideoEntity, VideoPurge


class Command(BaseCommand):
    help = "Delete a video id and everything it has, or retry unfinished deletes."

    def add_arguments(self, parser):
        parser.add_argument("--account")
        parser.add_argument("--video", type=int)
        parser.add_argument("--pending", action="store_true", help="retry every unfinished delete")

    def handle(self, *args, **opts):
        if opts["pending"]:
            purges = list(VideoPurge.objects.exclude(state=VideoPurge.State.DONE).order_by("pk"))
        elif opts.get("account") and opts.get("video"):
            entity = VideoEntity.all_objects.filter(pk=opts["video"], account_id=str(opts["account"])).first()
            if entity is None:
                raise CommandError("no such video for that account")
            purges = [ledger.request_delete(entity, wait=True)]
            for p in purges:
                self._report(p)
            return
        else:
            raise CommandError("give --account and --video, or --pending")
        for p in purges:
            self._report(ledger.run_purge(p.pk))

    def _report(self, purge):
        self.stdout.write(f"video {purge.account_id}/{purge.video_pk}: {purge.state} "
                          f"(attempt {purge.attempts}) {purge.steps}"
                          + (f" waiting on: {purge.last_error}" if purge.last_error else ""))
