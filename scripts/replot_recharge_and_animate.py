#!/usr/bin/env python
"""
Replot recharge maps with RdYlBu colormap and create animation.
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
from PIL import Image

import builtins
_print = builtins.print
def print(*args, **kwargs):
    kwargs['flush'] = True
    _print(*args, **kwargs)

BASE = Path(__file__).resolve().parent.parent
RECHARGE_DIR = BASE / "output/global_recharge_monthly_2024"

MONTHS = ['feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

# Fixed colorbar range for consistent animation
FIXED_VMIN = -5.0  # mm/day
FIXED_VMAX = 5.0   # mm/day


def plot_recharge_map(df, month_label, out_path):
    """Plot satellite-style recharge map with RdYlBu colormap."""
    try:
        from cartopy.io.img_tiles import GoogleTiles
        class ESRIWorldImagery(GoogleTiles):
            def _image_url(self, tile):
                x, y, z = tile
                return (f'https://server.arcgisonline.com/ArcGIS/rest/services/'
                        f'World_Imagery/MapServer/tile/{z}/{y}/{x}')
        tile_source = ESRIWorldImagery()
        use_tiles = True
    except:
        use_tiles = False

    # Fixed colorbar range for consistent animation
    vmin, vmax = FIXED_VMIN, FIXED_VMAX

    fig = plt.figure(figsize=(20, 10), facecolor='none')

    # Fixed axes position for minimal margins
    ax_pos = [0.01, 0.02, 0.85, 0.96]

    if use_tiles:
        ax = fig.add_axes(ax_pos, projection=tile_source.crs)
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.add_image(tile_source, 3)
    else:
        ax = fig.add_axes(ax_pos, projection=ccrs.PlateCarree())
        ax.set_extent([-180, 180, -60, 75], crs=ccrs.PlateCarree())
        ax.stock_img()

    ax.add_feature(cfeature.COASTLINE, linewidth=0.3, edgecolor='black', zorder=2)

    sc = ax.scatter(df['lon'], df['lat'], c=df['recharge_mm_day'],
                    cmap='RdYlBu', vmin=vmin, vmax=vmax, s=12,
                    edgecolors='none', alpha=0.9,
                    transform=ccrs.PlateCarree(), zorder=3, rasterized=True)

    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])
    cbar = plt.colorbar(sc, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Recharge (mm/day)', fontsize=12, color='black')
    cbar.ax.tick_params(colors='black')

    ax.text(0.02, 0.98, month_label,
            transform=ax.transAxes, fontsize=18, fontweight='bold', color='black',
            ha='left', va='top')

    plt.savefig(out_path, dpi=200, transparent=True)
    plt.close()


def main():
    print("=" * 70)
    print("REPLOT RECHARGE MAPS WITH RdYlBu + CREATE ANIMATION")
    print("=" * 70)

    for month in MONTHS:
        csv_path = RECHARGE_DIR / f"recharge_{month}_2024.csv"
        if not csv_path.exists():
            print(f"  {month}: CSV not found, skipping")
            continue

        df = pd.read_csv(csv_path)

        valid = df[
            (df['recharge_mm_day'] >= -10) &
            (df['recharge_mm_day'] <= 10) &
            (~df['recharge_mm_day'].isna())
        ].copy()

        if len(valid) == 0:
            print(f"  {month}: No valid pixels")
            continue

        png_path = RECHARGE_DIR / f"recharge_{month}_2024_satellite.png"
        plot_recharge_map(valid, month.capitalize(), png_path)
        print(f"  {month}: {len(valid):,} pixels -> {png_path.name}")

    print("\n" + "=" * 70)
    print("CREATING ANIMATION")
    print("=" * 70)

    INTERP_FRAMES = 3

    def blend_images(img1, img2, alpha):
        arr1 = np.array(img1, dtype=np.float32)
        arr2 = np.array(img2, dtype=np.float32)
        blended = (1 - alpha) * arr1 + alpha * arr2
        return blended.astype(np.uint8)

    raw_images = []
    for month in MONTHS:
        img_path = RECHARGE_DIR / f"recharge_{month}_2024_satellite.png"
        if img_path.exists():
            img = Image.open(img_path)
            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')
            raw_images.append((month, img))
            print(f"  Loaded: {month} - {img.size}")

    if len(raw_images) < 2:
        print("  Not enough images for animation")
        return

    # Find minimum dimensions (to avoid stretching)
    min_width = min(img.width for _, img in raw_images)
    min_height = min(img.height for _, img in raw_images)
    TARGET_WIDTH = min_width if min_width % 2 == 0 else min_width - 1
    TARGET_HEIGHT = min_height if min_height % 2 == 0 else min_height - 1
    print(f"  Target size: {TARGET_WIDTH}x{TARGET_HEIGHT}")

    images = []
    for month, img in raw_images:
        img = img.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.LANCZOS)
        images.append(img)

    all_frames = []
    for i in range(len(images)):
        all_frames.append(np.array(images[i]))
        next_i = (i + 1) % len(images)
        for j in range(1, INTERP_FRAMES + 1):
            alpha = j / (INTERP_FRAMES + 1)
            blended = blend_images(images[i], images[next_i], alpha)
            all_frames.append(blended)

    print(f"  Total frames: {len(all_frames)}")

    gif_path = RECHARGE_DIR / "recharge_2024_animation.gif"
    pil_frames = [Image.fromarray(f) for f in all_frames]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=100,
        loop=0
    )
    print(f"  GIF saved: {gif_path}")
    print(f"  GIF size: {os.path.getsize(gif_path) / 1e6:.1f} MB")

    # Save MP4
    mp4_path = RECHARGE_DIR / "recharge_2024_animation.mp4"
    try:
        import imageio
        writer = imageio.get_writer(str(mp4_path), fps=10, quality=8, macro_block_size=1)
        for frame in all_frames:
            writer.append_data(frame)
        writer.close()
        print(f"  MP4 saved: {mp4_path}")
        print(f"  MP4 size: {os.path.getsize(mp4_path) / 1e6:.1f} MB")
    except Exception as e:
        print(f"  MP4 failed: {e}")

    print("\nDone!")


if __name__ == "__main__":
    main()
