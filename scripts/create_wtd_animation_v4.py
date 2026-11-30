#!/usr/bin/env python3
"""Create animated GIF and MP4 of V4 monthly WTD predictions for 2024."""

import os
from PIL import Image
import imageio
import numpy as np

print("=" * 70, flush=True)
print("CREATE WTD ANIMATION (V4)", flush=True)
print("=" * 70, flush=True)

pred_dir = '/path/to/project/Recharge_Xgboost_montzka/output/global_predictions_monthly_2024_v4'
out_dir = pred_dir
os.makedirs(out_dir, exist_ok=True)

gif_path = os.path.join(out_dir, 'wtd_2024_v4_animation.gif')
mp4_path = os.path.join(out_dir, 'wtd_2024_v4_animation.mp4')

months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
          'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

print("\nLoading images...", flush=True)
raw_images = []
for month in months:
    img_path = os.path.join(pred_dir, f'wtd_{month}_2024_satellite.png')
    if os.path.exists(img_path):
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (0, 0, 0))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != 'RGB':
            img = img.convert('RGB')
        raw_images.append((month, img))
        print(f"  Loaded: {month} - {img.size}", flush=True)
    else:
        print(f"  Missing: {img_path}", flush=True)

min_width = min(img.width for _, img in raw_images)
min_height = min(img.height for _, img in raw_images)
TARGET_WIDTH = min_width if min_width % 2 == 0 else min_width - 1
TARGET_HEIGHT = min_height if min_height % 2 == 0 else min_height - 1
print(f"\nTarget size: {TARGET_WIDTH}x{TARGET_HEIGHT}", flush=True)

images = []
for month, img in raw_images:
    img = img.resize((TARGET_WIDTH, TARGET_HEIGHT), Image.LANCZOS)
    images.append(img)

print(f"\nTotal images: {len(images)}", flush=True)

if len(images) == 12:
    print("\nCreating GIF...", flush=True)
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=800,
        loop=0
    )
    print(f"  GIF saved: {gif_path}", flush=True)
    print(f"  File size: {os.path.getsize(gif_path) / 1e6:.1f} MB", flush=True)

    # Create MP4 with interpolation
    print("\nCreating MP4...", flush=True)
    INTERP_FRAMES = 3
    
    def blend_images(img1, img2, alpha):
        arr1 = np.array(img1, dtype=np.float32)
        arr2 = np.array(img2, dtype=np.float32)
        blended = (1 - alpha) * arr1 + alpha * arr2
        return blended.astype(np.uint8)
    
    all_frames = []
    for i in range(len(images)):
        all_frames.append(np.array(images[i]))
        next_i = (i + 1) % len(images)
        for j in range(1, INTERP_FRAMES + 1):
            alpha = j / (INTERP_FRAMES + 1)
            blended = blend_images(images[i], images[next_i], alpha)
            all_frames.append(blended)
    
    writer = imageio.get_writer(mp4_path, fps=10, quality=8, macro_block_size=1)
    for frame in all_frames:
        writer.append_data(frame)
    writer.close()
    
    print(f"  MP4 saved: {mp4_path}", flush=True)
    print(f"  File size: {os.path.getsize(mp4_path) / 1e6:.1f} MB", flush=True)
    print(f"  Total frames: {len(all_frames)}", flush=True)

print("\nDone!", flush=True)
