#!/usr/bin/env python3
"""Download free HDRI environment maps from Poly Haven.

These HDRIs are CC0 licensed (public domain) and free for any use.
See: https://polyhaven.com/hdris

Usage:
    python scripts/download_hdris.py [--output-dir DIR] [--resolution RES] [--count N]

Options:
    --output-dir DIR    Output directory (default: assets/hdri)
    --resolution RES    Resolution: 1k, 2k, 4k (default: 1k)
    --count N           Number of HDRIs to download (default: 10)
    --category CAT      Category filter (default: indoor)

Categories available: indoor, outdoor, studio, nature, urban, skies
"""

import argparse
import json
import sys
import urllib.request
import urllib.error
from pathlib import Path

# Curated list of diverse indoor/environment HDRIs good for Go board scenes
RECOMMENDED_HDRIS = [
    # Indoor environments
    "brown_photostudio_02",  # Photography studio
    "studio_small_03",       # Small studio
    "photo_studio_loft_hall", # Loft studio
    "wooden_lounge",         # Wooden interior
    "hotel_room",            # Hotel room
    "small_empty_room_1",    # Empty room
    "christmas_photo_studio", # Warm studio
    "artist_workshop",       # Workshop
    "vintage_measuring_lab", # Lab/office
    "abandoned_hall_01",     # Dramatic hall
    # Additional variety
    "urban_street_01",       # Urban outdoor
    "kloppenheim_06",        # Overcast outdoor
    "lebombo",               # Nature
    "rogland_clear_night",   # Night sky
    "industrial_sunset_puresky", # Sunset
]


def get_hdri_list(category: str | None = None) -> list[dict]:
    """Fetch list of available HDRIs from Poly Haven API."""
    url = "https://api.polyhaven.com/assets?t=hdris"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode())
            return data
    except urllib.error.URLError as e:
        print(f"Error fetching HDRI list: {e}")
        return {}


def download_hdri(name: str, output_dir: Path, resolution: str = "1k") -> bool:
    """Download a single HDRI from Poly Haven."""
    # Get HDRI info
    info_url = f"https://api.polyhaven.com/files/{name}"
    try:
        with urllib.request.urlopen(info_url, timeout=30) as response:
            info = json.loads(response.read().decode())
    except urllib.error.URLError as e:
        print(f"  Error fetching info for {name}: {e}")
        return False

    # Find the HDR download URL
    try:
        hdri_data = info.get("hdri", {})
        res_data = hdri_data.get(resolution, {})
        hdr_info = res_data.get("hdr", {})
        download_url = hdr_info.get("url")

        if not download_url:
            print(f"  No {resolution} HDR available for {name}")
            return False
    except (KeyError, TypeError) as e:
        print(f"  Error parsing info for {name}: {e}")
        return False

    # Download the file
    output_path = output_dir / f"{name}_{resolution}.hdr"
    if output_path.exists():
        print(f"  Already exists: {output_path.name}")
        return True

    print(f"  Downloading {output_path.name}...")
    try:
        urllib.request.urlretrieve(download_url, output_path)
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"  Downloaded: {output_path.name} ({size_mb:.1f} MB)")
        return True
    except urllib.error.URLError as e:
        print(f"  Error downloading {name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download HDRIs from Poly Haven")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="assets/hdri",
        help="Output directory",
    )
    parser.add_argument(
        "--resolution",
        type=str,
        default="1k",
        choices=["1k", "2k", "4k"],
        help="HDRI resolution",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of HDRIs to download",
    )
    parser.add_argument(
        "--list-all",
        action="store_true",
        help="List all available HDRIs and exit",
    )
    args = parser.parse_args()

    # Resolve output directory
    script_dir = Path(__file__).parent.parent
    output_dir = script_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.list_all:
        print("Fetching available HDRIs...")
        hdris = get_hdri_list()
        print(f"\nFound {len(hdris)} HDRIs:\n")
        for name in sorted(hdris.keys()):
            print(f"  {name}")
        return

    print(f"Downloading {args.count} HDRIs to {output_dir}")
    print(f"Resolution: {args.resolution}")
    print()

    # Download recommended HDRIs
    hdris_to_download = RECOMMENDED_HDRIS[: args.count]
    successful = 0

    for name in hdris_to_download:
        if download_hdri(name, output_dir, args.resolution):
            successful += 1

    print()
    print(f"Downloaded {successful}/{len(hdris_to_download)} HDRIs")
    print(f"Output directory: {output_dir}")

    if successful > 0:
        print()
        print("To use with dataset generation:")
        print(f"  blender --background --python scripts/generate_dataset.py -- --hdri-dir {args.output_dir}")


if __name__ == "__main__":
    main()
