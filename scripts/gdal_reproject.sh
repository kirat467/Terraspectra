#!/usr/bin/env bash
# Optional GDAL equivalent of the reprojection in step 3.
# Usage: bash scripts/gdal_reproject.sh input.tif output.tif
gdalwarp -t_srs EPSG:4326 -tr 0.0003 0.0003 -r bilinear -srcnodata nan -dstnodata nan "$1" "$2"
gdalinfo "$2" | head -40
