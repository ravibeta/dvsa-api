"""Object store helpers: what a tracked object looked like, where it went and what it did.

Pure modules (numpy / OpenCV / shapely, no Django) used by :mod:`apps.videos.object_store`:

- :mod:`.collect` keeps the clearest crop of each track and a few keyframes while a pipeline runs;
- :mod:`.derive` turns sightings into per-track figures (stops, heading, path, size, colour);
- :mod:`.georef` places first-frame (``ref``) coordinates on the stored orthomosaic;
- :mod:`.scene` evaluates area and line filters on a track's path;
- :mod:`.heatmap` accumulates activity, dwell and path grids.
"""
