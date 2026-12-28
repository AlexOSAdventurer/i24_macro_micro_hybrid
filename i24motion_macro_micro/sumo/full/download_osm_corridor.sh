#!/usr/bin/env bash
# Download the OpenStreetMap road network around the full I-24 MOTION corridor
# (MM ~58.7 to ~62.9) from the Overpass API.
#
# The extract holds every highway class a ramp can end on, not just I-24 and
# its ramps: build_i24_full_network.py needs the local roads to tell where a
# ramp meets a non-I-24 road (the ramp's external source or sink). It then drops
# them before netconvert runs.
#
# Overpass serves the CURRENT OSM state, so a later download can differ. The
# file's <meta osm_base=...> stamp records which state was fetched; keep the
# downloaded file with any network built from it.
#
# Usage:  ./download_osm_corridor.sh [output.osm]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-${HERE}/osm/i24_corridor.osm}"
mkdir -p "$(dirname "${OUT}")"

# south, west, north, east -- the corridor's mile-marker extent, padded so
# that interchange ramps reach their local-road terminals inside the box.
BBOX="35.995,-86.675,36.056,-86.598"
HIGHWAYS="motorway|motorway_link|trunk|trunk_link|primary|primary_link|secondary|secondary_link|tertiary|tertiary_link|unclassified|residential|service"

QUERY="[out:xml][timeout:180];(way[\"highway\"~\"^(${HIGHWAYS})\$\"](${BBOX}););(._;>;);out meta;"

TMP="$(mktemp "${OUT}.XXXXXX")"
trap 'rm -f "${TMP}"' EXIT

curl --fail --silent --show-error --max-time 300 \
    --user-agent "i24-corridor-map-builder" \
    --data-urlencode "data=${QUERY}" \
    -o "${TMP}" \
    https://overpass-api.de/api/interpreter

# Overpass reports query errors inside a 200 response; refuse to keep those.
if ! grep -q "<osm " "${TMP}" || grep -q "<remark>" "${TMP}"; then
    echo "Overpass returned an error or an empty result:" >&2
    grep -o "<remark>.*</remark>" "${TMP}" >&2 || head -c 500 "${TMP}" >&2
    exit 1
fi

mv "${TMP}" "${OUT}"
trap - EXIT
echo "wrote ${OUT} ($(du -h "${OUT}" | cut -f1)), $(grep -o 'osm_base="[^"]*"' "${OUT}")"
