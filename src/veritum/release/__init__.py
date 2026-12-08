"""Installable release: pinned data versions, fresh-install setup and report comparison.

- `pins`: the pinned data versions a fresh install downloads (`configs/data_pins.yaml`, exported
  from `data/manifest.yaml`: URL, size, sha256 and license of each raw file, and the processed
  tables the dev variants read, with how each is built).
- `setup`: `veritum data setup`: download, check sha256, record in `data/manifest.yaml`, build
  the processed tables VERITUM can build, and report what is missing.
- `compare`: two reports equal apart from timestamps (incl. run-date stamps), call IDs and cache
  blocks (the dev regression and the fresh-install check).
"""
