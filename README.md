# Galaxy S24 raw extraction

Tools for turning Samsung Galaxy S24 raw captures (Open Camera DNG, Camera2 DngCreator) and
other camera raws into Bayer mosaics and metadata for the AI-ISP / sensorsim pipeline.

## Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| `extract_bayer.py` | Extract the raw Bayer mosaic, embedded JPEG and all metadata from DNG, ARW, RAF, ORF, NEF (LibRaw via rawpy, with a tifffile fallback for DNG). |
| `sony_arw2_decode.py` | Step-by-step numpy decoder for Sony Compressed RAW (ARW2 / cRAW), bit-exact with LibRaw. |
| `decompand.py` | Black level, knee-point decompanding and gamma tone mapping for a headerless `.raw`. |
| `dng_to_aiisp.py` | Convert Open Camera DNGs (+ JPEG) to sensorsim capture records (`inference` or `training` mode). |
| `hdr_burst_to_aiisp.py` | Merge a bracketed burst of DNGs into one companded HDR raw + sensorsim-style JSON. Uses `dng_to_aiisp.py` from the same folder. |

## Browser GUI

A local web page for the same tools. It runs on Python 3 and works on Windows, macOS and Linux.

```
python gui/server.py --open        # starts the server and opens http://127.0.0.1:8765
```

Without `--open`, start the server and visit that address yourself.

- **Pick captures:** browse folders, filter, and click (Shift+click for a range). DNGs show ISO,
  shutter and whether the paired JPEG is present.
- **HDR bursts are found for you:** bracketed DNGs (Open Camera `_0/_1/_2` names, or frames shot
  within 3 s) appear as a card with their EV spread. Click **Merge now**.
- **It suggests the tool:** the right panel says which tool fits the selection and why, and the
  plan line says exactly what will be written where before you press **Run**.
- **Every option is explained**, with rarely used ones under *Advanced*. Your options, folder and
  recent folders are remembered.
- **Results:** live log, plain-language hints when a run fails, output files marked *new*, quick
  previews of DNGs and `.raw` mosaics, one-click **Decompand** on an HDR/extract JSON, and
  **Open folder** in your file manager.

The server binds to 127.0.0.1 only and rejects other hosts. It can read and write any file your
user account can, so don't expose it to a network. numpy (already needed by the scripts) enables
the ISO/shutter columns and previews.

## Install

```
pip install -U numpy rawpy tifffile imagecodecs pillow
```

`exiftool` on PATH is optional and adds a full metadata dump.

## Quick use

```
python scripts/extract_bayer.py photo.dng --info
python scripts/extract_bayer.py DCIM/OpenCamera -r --out-dir out/raw
python scripts/decompand.py --meta out/raw/photo_meta.json --output-bitdepth 8 --gamma 2.2
python scripts/dng_to_aiisp.py --mode training DCIM/OpenCamera --out-dir data/s24/train
python scripts/hdr_burst_to_aiisp.py IMG_1.dng IMG_2.dng IMG_3.dng --out-dir data/s24/hdr
```

`hdr_burst_to_aiisp.py` needs `dng_to_aiisp.py` in the same folder as the script. Run
`python scripts/hdr_burst_to_aiisp.py --info ...` first to check the burst's exposures.

## Notes

- The HDR merge does no frame alignment, so handheld bursts ghost on moving content.
- The `hdr` and `output` values in the HDR JSON (`"burst"`, `"companded"`) are this project's
  own labels. They have not been checked against sensorsim's `record.py`, which is not in this repo.
