"""Video URLs."""

from django.urls import path
from rest_framework.routers import DefaultRouter

from . import object_views, views

app_name = 'videos'

router = DefaultRouter()
router.register(r'video-entities', views.VideoEntityViewSet, basename='video-entity')

urlpatterns = [
    path('', views.VideoListCreateView.as_view(), name='video_list'),
    path('<int:pk>/', views.VideoRetrieveUpdateDestroyView.as_view(), name='video_detail'),
    path('<int:pk>/process/', views.VideoProcessView.as_view(), name='video_process'),
    # Artifact ledger: everything one account video has (docs/object_store_plan.md §3.1, step 4).
    path('<int:pk>/catalog/', object_views.VideoCatalogAPIView.as_view(), name='video-catalog'),
    # Ported account-scoped pipeline endpoints.
    path('upload-video/', views.VideoUploadAPIView.as_view(), name='upload-video'),
    path('chat/', views.ChatAPIView.as_view(), name='chat'),
    # Raw qwen2.5vl:7b (Ollama) baseline — a peer of chat/ for direct comparison.
    path('baseline-test/', views.BaselineTestAPIView.as_view(), name='baseline-test'),
    # Direct tool: extract the four survey-area corner frames (bypasses RAG/agent).
    path('corners/', views.CornersAPIView.as_view(), name='corners'),
    # Direct tool: unreferenced orthomosaic via OpenDroneMap (background job; GET polls).
    path('orthomosaic/', views.OrthomosaicAPIView.as_view(), name='orthomosaic'),
    # Direct tool: extract salient/stride frames into the shared blob layout.
    path('extract-frames/', views.FrameExtractAPIView.as_view(), name='extract-frames'),
    # Direct tool: annotated vehicle tracking MP4 (detect + track + moving/stationary).
    path('vehicles/', views.VehicleTrackingAPIView.as_view(), name='vehicles'),
    # Direct tool: VGGT 3D reconstruction + semantic map (background job; GET polls).
    path('vggt-slam/', views.VggtSlamAPIView.as_view(), name='vggt-slam'),
    # Object store: query, count and map tracked objects; zones for area/line filters.
    path('objects/', object_views.ObjectListAPIView.as_view(), name='objects'),
    path('objects/stats/', object_views.ObjectStatsAPIView.as_view(), name='objects-stats'),
    path('objects/heatmap/', object_views.ObjectHeatmapAPIView.as_view(), name='objects-heatmap'),
    path('zones/', object_views.ZoneListCreateAPIView.as_view(), name='zones'),
    path('zones/<int:pk>/', object_views.ZoneDetailAPIView.as_view(), name='zone-detail'),
] + router.urls
