#!/usr/bin/env python3
"""
Create smooth animated GIF/MP4 of monthly recharge for 2024.
Note: Only Feb-Dec (11 months) - January has no spin-up.
"""

import os
import numpy as np
from PIL import Image
import imageio

recharge_dir = '/path/to/project/Recharge_Xgboost_montzka/output/global_recharge_monthly_2024'
gif_path = os.path.join(recharge_dir, 'recharge_2024_animation.gif')
mp4_path = os.path.join(recharge_dir, 'recharge_2024_animation.mp4')

# Months (Feb-Dec only, no January)
months = ['feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']

# Number of interpolated frames between each month
INTERP_FRAMES = 3

SCALE = 0.30

def blend_images(img1, img2, alpha):
    """Blend two images with alpha (0=img1, 1=img2)"""
    arr1 = np.array(img1, dtype=np.float32)
    arr2 = np.array(img2, dtype=np.float32)
    blended = (1 - alpha) * arr1 + alpha * arr2
    return Image.fromarray(blended.astype(np.uint8))

print("Loading images...")
orig_images = []

# Fixed target size for all frames
TARGET_SIZE = (848, 424)

for month in months:
    img_path = os.path.join(recharge_dir, f'recharge_{month}_2024_satellite.png')
    if os.path.exists(img_path):
        img = Image.open(img_path)
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (0, 0, 0))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != 'RGB':
            img = img.convert('RGB')

        img = img.resize(TARGET_SIZE, Image.LANCZOS)

        orig_images.append(img)
        print(f"  Loaded: {month} -> {TARGET_SIZE}")
    else:
        print(f"  Missing: {img_path}")

print(f"\nTotal original images: {len(orig_images)}")

if len(orig_images) != 11:
    print(f"Warning: Expected 11 months (Feb-Dec), got {len(orig_images)}")

if len(orig_images) < 2:
    print("Error: Need at least 2 images for animation!")
    exit(1)

print(f"\nCreating smooth animation with {INTERP_FRAMES} interpolated frames between months...")
all_frames = []

for i in range(len(orig_images)):
    all_frames.append(orig_images[i])

    # Add interpolated frames to next month
    next_i = (i + 1) % len(orig_images)
    for j in range(1, INTERP_FRAMES + 1):
        alpha = j / (INTERP_FRAMES + 1)
        blended = blend_images(orig_images[i], orig_images[next_i], alpha)
        all_frames.append(blended)

print(f"Total frames: {len(all_frames)}")

duration = 100  # 100ms per frame

all_frames[0].save(
    gif_path,
    save_all=True,
    append_images=all_frames[1:],
    duration=duration,
    loop=0,
    optimize=True
)

print(f"\nGIF saved: {gif_path}")
print(f"GIF size: {os.path.getsize(gif_path) / 1e6:.1f} MB")

# Convert to MP4
print("\nConverting to MP4...")
frames_np = []
for frame in all_frames:
    arr = np.array(frame)
    h, w = arr.shape[:2]
    if h % 2 != 0:
        h -= 1
    if w % 2 != 0:
        w -= 1
    frames_np.append(arr[:h, :w])

imageio.mimwrite(mp4_path, frames_np, fps=10, codec='libx264', quality=8)

print(f"MP4 saved: {mp4_path}")
print(f"MP4 size: {os.path.getsize(mp4_path) / 1e6:.1f} MB")
print(f"Total duration: {len(all_frames) * 0.1:.1f} seconds per loop")
