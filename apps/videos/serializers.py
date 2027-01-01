"""Video serializers."""

from rest_framework import serializers
from .models import Video, VideoEntity

class VideoSerializer(serializers.ModelSerializer):
    """Serializer for video model."""
    user_email = serializers.CharField(source='user.email', read_only=True)
    
    class Meta:
        model = Video
        fields = [
            'id', 'user_email', 'title', 'description', 'file', 'thumbnail',
            'duration', 'file_size', 'resolution', 'frame_rate',
            'latitude', 'longitude', 'altitude', 'location_name',
            'status', 'is_public', 'tags', 'metadata',
            'created_at', 'updated_at', 'processed_at'
        ]
        read_only_fields = ['id', 'user_email', 'created_at', 'updated_at', 'processed_at']
    
    def create(self, validated_data):
        validated_data['user'] = self.context['request'].user
        return super().create(validated_data)


class VideoEntitySerializer(serializers.ModelSerializer):
    """Serializer for the account-scoped VideoEntity (ported pipeline).

    ``sas_url`` is returned with a freshly minted read SAS: the stored one was
    signed at upload time and expires (the console's player then gets 403 and
    shows a blank 0:00 video). Only blobs in our own storage account are
    re-signed (see ``vehicles.fresh_source_url``); anything else, or any
    failure, returns the stored URL unchanged.

    The single-video response (``retrieve``) also carries ``poster_url``: a
    read SAS for a still frame used as the player's cover image (shown before
    playback and in print, where browsers never render a video frame). The
    first extracted frame is preferred, then the first VGGT keyframe; ``None``
    when neither exists. Lists skip it so they never make storage calls.
    """

    POSTER_CANDIDATES = (
        '{account}/images/{pk}/frame0.jpg',
        '{account}/images/{pk}/vggt/data/keyframes/frame_0001.jpg',
    )

    class Meta:
        model = VideoEntity
        fields = '__all__'
        # Set by the server only. A user who could repoint sas_url could make a delete remove
        # another video's file; status is how a delete hides the video.
        read_only_fields = ('account_id', 'sas_url', 'video_url', 'index_name', 'status')

    def to_representation(self, instance):
        data = super().to_representation(instance)
        if data.get('sas_url'):
            data['sas_url'] = self._playable_url(data['sas_url'])
        view = self.context.get('view')
        if getattr(view, 'action', None) == 'retrieve':
            data['poster_url'] = self._poster_url(instance)
        return data

    def _config(self):
        from core.azure.config import AzureEnvironmentConfig  # noqa: PLC0415

        if not hasattr(self, '_azure_config'):
            self._azure_config = AzureEnvironmentConfig.from_settings()
        return self._azure_config

    def _playable_url(self, url):
        from .vehicles import fresh_source_url  # noqa: PLC0415

        try:
            return fresh_source_url(self._config(), url)
        except Exception:  # noqa: BLE001 - never fail a listing over a URL
            return url

    def _poster_url(self, instance):
        from core.azure import blob as azure_blob  # noqa: PLC0415

        try:
            config = self._config()
            container = azure_blob.service_client(config).get_container_client(config.input_container)
            for pattern in self.POSTER_CANDIDATES:
                name = pattern.format(account=instance.account_id, pk=instance.pk)
                if container.get_blob_client(name).exists():
                    return azure_blob.read_sas_for_blob(config, name, ttl_hours=2)
        except Exception:  # noqa: BLE001 - a missing cover image must never fail the request
            return None
        return None


class FrameExtractRequestSerializer(serializers.Serializer):
    """Request body for ``POST /api/v1/videos/extract-frames/``."""

    account_id = serializers.CharField()
    video_sas_url = serializers.CharField(required=False, allow_blank=True)
    sas_url = serializers.CharField(required=False, allow_blank=True)
    video_id = serializers.IntegerField(required=False)
    stride = serializers.FloatField(required=False, default=10.0, min_value=0.1)

    def resolved_sas_url(self):
        data = self.validated_data
        return data.get("video_sas_url") or data.get("sas_url") or None


class FrameResultSerializer(serializers.Serializer):
    """One extracted frame in the paginated response."""

    frame_number = serializers.IntegerField()
    blob_name = serializers.CharField()
    sas_url = serializers.CharField()
    t = serializers.FloatField(required=False, allow_null=True)
