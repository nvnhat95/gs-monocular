# Gaussian splatting from monocular models

## Installation
Download and install [SHARP model](https://github.com/apple/ml-sharp)

## Development
Run this command to produce gaussians for a mipnerf360 scene

```bash
python multi_view_inference.py \
    --dataset /path/to/mipnerf360/scene \
    --num-views 20 \                     # K camera views to sample
    --num-gaussians 3000000 \            # N final gaussians to save
    --sampling-method random             # or 'fps'
```