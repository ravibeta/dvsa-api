"""Video models."""

from urllib.parse import urlparse

from django.db import models
from django.contrib.auth import get_user_model

User = get_user_model()

class Video(models.Model):
    """Video model for drone footage."""
    STATUS_CHOICES = [
        ('uploaded', 'Uploaded'),
        ('processing', 'Processing'),
        ('processed', 'Processed'),
        ('failed', 'Failed'),
    ]
    
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='videos')
    title = models.CharField(max_length=255)
    description = models.TextField(blank=True, null=True)
    file = models.FileField(upload_to='videos/')
    thumbnail = models.ImageField(upload_to='thumbnails/', blank=True, null=True)
    
    duration = models.IntegerField(blank=True, null=True)
    file_size = models.BigIntegerField(blank=True, null=True)
    resolution = models.CharField(max_length=20, blank=True, null=True)
    frame_rate = models.DecimalField(max_digits=5, decimal_places=2, blank=True, null=True)
    
    latitude = models.DecimalField(max_digits=9, decimal_places=6, blank=True, null=True)
    longitude = models.DecimalField(max_digits=9, decimal_places=6, blank=True, null=True)
    altitude = models.DecimalField(max_digits=10, decimal_places=2, blank=True, null=True)
    location_name = models.CharField(max_length=255, blank=True, null=True)
    
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='uploaded')
    is_public = models.BooleanField(default=False)
    
    tags = models.CharField(max_length=500, blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    processed_at = models.DateTimeField(blank=True, null=True)
    
    class Meta:
        ordering = ['-created_at']
        indexes = [
            models.Index(fields=['user', '-created_at']),
            models.Index(fields=['status']),
        ]
    
    def __str__(self):
        return self.title


class VideoEntity(models.Model):
    """Account-scoped drone video (ported from ezvision my_droneworld_api).

    Distinct from :class:`Video` (the user-owned upload model): ``VideoEntity``
    is keyed on ``account_id`` and a blob ``sas_url`` and drives the Azure
    ingestion/indexing pipeline in :mod:`core.azure`. A ``post_save`` signal
    kicks off indexing (see ``apps/videos/signals.py``).
    """

    class Status(models.TextChoices):
        INITIALIZED = "Initialized", "Initialized"
        PROCESSING = "Processing", "Processing"
        COMPLETED = "Completed", "Completed"
        CANCELED = "Canceled", "Canceled"
        RESERVED = "Reserved", "Reserved"

    account_id = models.CharField(max_length=255)
    video_url = models.CharField(null=True, blank=True, max_length=1024)
    index_name = models.CharField(null=True, blank=True, max_length=255)
    sas_url = models.URLField(max_length=500)
    file_name = models.CharField(null=True, blank=True, max_length=255)
    status = models.CharField(max_length=20, choices=Status.choices,
                              default=Status.INITIALIZED)
    created = models.DateTimeField(auto_now_add=True)
    modified = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"VideoEntity(id={self.id}, account_id={self.account_id}, status={self.status})"

    def create_video(self, account_id, sas_url=None):
        self.account_id = account_id
        self.sas_url = sas_url
        self.file_name = self.get_name_from_url(sas_url)
        self.status = self.Status.INITIALIZED
        self.save()

    def update_video(self, **kwargs):
        for field_name, value in kwargs.items():
            if hasattr(self, field_name):
                setattr(self, field_name, value)
        self.status = self.Status.INITIALIZED
        self.save()

    def delete_video(self):
        self.delete()

    @staticmethod
    def get_name_from_url(sas_url):
        if not sas_url:
            return None
        return urlparse(sas_url).path.split("/")[-1]


class ImageEntity(models.Model):
    """A single extracted/derived frame belonging to a :class:`VideoEntity`."""

    video = models.ForeignKey(VideoEntity, related_name="images", on_delete=models.CASCADE)
    account_id = models.CharField(max_length=255)
    video_url = models.CharField(null=True, blank=True, max_length=1024)
    index_name = models.CharField(max_length=255)
    sas_url = models.CharField(max_length=1024)
    description = models.TextField(null=True, blank=True, max_length=4096)
    timestamp = models.TimeField(null=True, blank=True)
    location = models.CharField(max_length=255, blank=True)
    status = models.CharField(max_length=255, blank=True)
    created = models.DateTimeField(auto_now_add=True)
    modified = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f"ImageEntity(id={self.id}, video_id={self.video_id})"

class ObjectTrack(models.Model):
    """One tracked object in one video: the object store (see ``docs/object_store_plan.md``).

    Belongs to exactly one of an account's :class:`VideoEntity` (``video``, written by the vehicle
    pipeline) or a user's :class:`Video` upload (``upload``, written by the generic SORT tracker).
    Positions live on :class:`TrackPoint`; ``ref`` is first-frame pixels, ``map`` the stored
    orthomosaic's pixels when the video could be registered to it.
    """

    SOURCE_VEHICLES = "vehicles"
    SOURCE_SORT = "sort"
    SOURCE_CHOICES = [(SOURCE_VEHICLES, "Vehicle pipeline"), (SOURCE_SORT, "Generic SORT tracker")]

    account_id = models.CharField(max_length=255, blank=True, db_index=True)
    video = models.ForeignKey(VideoEntity, null=True, blank=True, on_delete=models.CASCADE,
                              related_name="object_tracks")
    upload = models.ForeignKey(Video, null=True, blank=True, on_delete=models.CASCADE,
                               related_name="object_tracks")
    source = models.CharField(max_length=16, choices=SOURCE_CHOICES)
    track_no = models.IntegerField()
    object_class = models.CharField(max_length=32, db_index=True)

    first_t = models.FloatField()
    last_t = models.FloatField()
    duration_s = models.FloatField()
    recorded_at = models.DateTimeField(null=True, blank=True, db_index=True)

    dominant_state = models.CharField(max_length=16, db_index=True)
    moving_s = models.FloatField(default=0.0)
    stationary_s = models.FloatField(default=0.0)
    unknown_s = models.FloatField(default=0.0)
    longest_stop_s = models.FloatField(default=0.0)
    stops = models.JSONField(default=list, blank=True)

    heading_deg = models.FloatField(null=True, blank=True)
    net_displacement_bl = models.FloatField(null=True, blank=True)
    path_length_bl = models.FloatField(null=True, blank=True)
    size_bl_px = models.FloatField(null=True, blank=True)
    size_m = models.FloatField(null=True, blank=True)
    mean_speed_bl_s = models.FloatField(null=True, blank=True)
    max_speed_bl_s = models.FloatField(null=True, blank=True)
    mean_speed_m_s = models.FloatField(null=True, blank=True)
    max_speed_m_s = models.FloatField(null=True, blank=True)

    colors = models.JSONField(default=list, blank=True)
    color_name = models.CharField(max_length=16, blank=True, db_index=True)
    thumbnail_blob = models.CharField(max_length=512, blank=True)

    ref_min_x = models.FloatField(null=True, blank=True)
    ref_min_y = models.FloatField(null=True, blank=True)
    ref_max_x = models.FloatField(null=True, blank=True)
    ref_max_y = models.FloatField(null=True, blank=True)
    map_min_x = models.FloatField(null=True, blank=True)
    map_min_y = models.FloatField(null=True, blank=True)
    map_max_x = models.FloatField(null=True, blank=True)
    map_max_y = models.FloatField(null=True, blank=True)

    quality = models.JSONField(default=dict, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["video_id", "upload_id", "track_no"]
        constraints = [
            models.CheckConstraint(
                condition=(models.Q(video__isnull=False, upload__isnull=True)
                           | models.Q(video__isnull=True, upload__isnull=False)),
                name="objecttrack_one_owner"),
            models.UniqueConstraint(fields=["video", "source", "track_no"],
                                    condition=models.Q(video__isnull=False),
                                    name="objecttrack_unique_video_track"),
            models.UniqueConstraint(fields=["upload", "source", "track_no"],
                                    condition=models.Q(upload__isnull=False),
                                    name="objecttrack_unique_upload_track"),
        ]

    def __str__(self):
        owner = f"video={self.video_id}" if self.video_id else f"upload={self.upload_id}"
        return f"ObjectTrack({owner}, {self.source} #{self.track_no}, {self.object_class})"

    @property
    def map_registered(self) -> bool:
        return bool((self.quality or {}).get("map_registered"))


class TrackPoint(models.Model):
    """One sighting of an :class:`ObjectTrack`."""

    track = models.ForeignKey(ObjectTrack, on_delete=models.CASCADE, related_name="points")
    t = models.FloatField()
    x1 = models.FloatField(null=True, blank=True)
    y1 = models.FloatField(null=True, blank=True)
    x2 = models.FloatField(null=True, blank=True)
    y2 = models.FloatField(null=True, blank=True)
    ref_x = models.FloatField()
    ref_y = models.FloatField()
    map_x = models.FloatField(null=True, blank=True)
    map_y = models.FloatField(null=True, blank=True)
    state = models.CharField(max_length=16, default="UNKNOWN")
    speed_bl_s = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ["track_id", "t"]
        indexes = [models.Index(fields=["track", "t"], name="trackpoint_track_t")]


class Zone(models.Model):
    """A named polygon or line drawn on a video's map (or first frame) for scene filters."""

    KIND_POLYGON, KIND_LINE = "polygon", "line"
    KIND_CHOICES = [(KIND_POLYGON, "Polygon"), (KIND_LINE, "Line")]
    SPACE_MAP, SPACE_REF = "map", "ref"
    SPACE_CHOICES = [(SPACE_MAP, "Orthomosaic pixels"), (SPACE_REF, "First-frame pixels")]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="zones")
    video = models.ForeignKey(VideoEntity, null=True, blank=True, on_delete=models.CASCADE,
                              related_name="zones")
    upload = models.ForeignKey(Video, null=True, blank=True, on_delete=models.CASCADE,
                               related_name="zones")
    name = models.CharField(max_length=120)
    kind = models.CharField(max_length=16, choices=KIND_CHOICES)
    space = models.CharField(max_length=8, choices=SPACE_CHOICES, default=SPACE_MAP)
    coords = models.JSONField()
    created = models.DateTimeField(auto_now_add=True)
    modified = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["id"]

    def __str__(self):
        return f"Zone({self.id}, {self.kind} {self.name!r})"
