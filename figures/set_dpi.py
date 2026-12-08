"""Write a PNG with 300 dpi metadata (and a LZW TIFF beside it). Usage: set_dpi.py in.png out.png"""

import sys

from PIL import Image

src, out = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGB")
im.save(out, dpi=(300, 300), optimize=True)
im.save(out.rsplit(".", 1)[0] + ".tiff", dpi=(300, 300), compression="tiff_lzw")
print(out, im.size, f"{im.size[0] / 300:.2f} x {im.size[1] / 300:.2f} in at 300 dpi")
