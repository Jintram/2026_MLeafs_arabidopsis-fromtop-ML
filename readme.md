


### Prerequisites

Make sure that https://github.com/Jintram/Cheeky-cells is installed.

### How to convert tif files to npy files for training

1. Use `dev/helpers/convert_tifs_to_npy.py` to convert to npy.
2. Make sure that the filename is `<original-name>_tile_seg.npy`.


The model parameters (.pth file) can be downloaded from:
- https://surfdrive.surf.nl/s/x2WJs69xiTKZkiX


### Things to do still

- Organize the training data
- Train again (use better LR schedule, like root project)
- Put the model online
