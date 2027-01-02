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
| `group_s24_captures.py` | Sort a folder of Open Camera RAW+JPG captures by lens, then by exposure bracket (DNGs, JPEGs and HDR JPEG of one shot). Report only unless `--out-dir` is given. Uses `dng_to_aiisp.py` from the same folder. |
| `dxo_deepprime_to_sensorsim.py` | Convert DxO's DeepPRIME sample raws (or any zip / folder of Bayer camera raws: NEF, ARW, CR2, CR3, ORF, RW2, PEF, DNG) to sensorsim captures, with a training and an inference JSON per photo. Uses `dng_to_aiisp.py` and `extract_bayer.py` from the same folder. DxO allows its samples only for assessing DxO software: training needs the owners' permission. |

The merge weights each exposure by its expected noise (DNG `NoiseProfile`) and keeps below-black samples,
so blacks are not lifted. The merged raw and its preview have **no white balance**: the preview looks green.

### Merge check thumbnail (`<name>_thumb.jpg`)

Every HDR merge also writes a 2 x 2 contact sheet next to the `.raw` (needs Pillow; `--no-thumbnail` to skip):

| | |
|---|---|
| **Longest frame alone**, no white balance | **HDR merge**: tone-mapped, no white balance |
| **Frame used**: which exposure each area comes from (seams sit on these borders) | **Ghost check**: red where frames disagree |

The ghost check compares block averages (8 x 8 pixels or larger) of every unclipped frame with the merge.
Motion, misalignment or a bad seam shows up as a difference above `--ghost-threshold` (default 10%) plus the
expected noise and black-level error. The verdict is **clean** when at most 0.5% of the compared blocks are
flagged and no more than 5% of the image had a frame rejected. It is printed, stored in the JSON under
`hdr_burst.artifact_check`, written in the sheet's header, and shown in the GUI after a merge.

### Many brackets at once

```
python scripts/merge_brackets.py C:\work\data\hawaii C:\work\data\hawaii-hdr
```

merges every `IMG_<time>_0/_1/_2.dng` bracket below the first folder and puts the merged raws, their JSON files, the phone's
`_HDR.jpg` and any single DNGs into the second one. `check/` holds the check sheets, `merged.csv` the verdicts. The source folder
is only read. Run it again to continue after a stop. Captures merged by an older version are checked again and
replaced only where the picture changes. `--list` shows what would be merged. Gain is written relative to ISO 100
for every capture (`--base-iso`), so that day and night captures are comparable.

### Alignment and deghosting

- **Another picture:** an exposure that does not show the same scene (the phone was already moved away) is left out. If none of
  them belong together, nothing is merged: `merge_brackets.py` copies the best single DNG instead.
- **Moving lights** (fireworks): where the main exposure is burnt out and the shorter ones show only the dark background, the
  main exposure is kept, as neutral white, instead of a dark hole.

Tests: `python -m pytest tests`

Open Camera shoots the bracket one exposure after another, so hand shake and anything that moves
would otherwise appear twice in the merge. Before merging:

- **Alignment** registers each frame to the *anchor* (the frame with the most well-exposed pixels),
  chained through neighbouring exposures. Phase correlation finds the shift and least squares refines it.
  Shifts under 0.25 px, or that do not improve the match, are not applied. Very dark bursts cannot be
  aligned, so keep the phone still. Translation only: no rotation or parallax.
  The shifted exposures keep their detail (windowed sinc, green carries the detail). Versions before 3 averaged neighbours
  (bilinear), which made bright areas softer: merge those captures again.
  At night a short exposure shows little more than the lamps. It is then aligned by them (`"by": "lights"` in the JSON). Versions
  before 4 left it unaligned, and its dark background was cut into the lamps as black holes.
- **Deghosting** compares every frame, block by block, with the anchor (or, where the anchor is clipped
  the nearest unclipped exposure). Where a frame disagrees by more than `--ghost-threshold` plus noise,
  it is left out there (grown by one block and feathered). Moving objects and light flicker both cause
  this. Those areas are shown **yellow** in the thumbnail. A burnt-out frame proves how bright a place is at least: where every
  usable frame shows clearly less (a firework, a flickering LED lamp), the burnt-out one is used, as white.

`--no-align` (tripod shots) and `--no-deghost` switch them off. The ghost check then measures what the
merge actually used.

The blend itself gives all four pixels of a Bayer quad the same weights, and a colour that clips nearby counts for
all of them. So all colours of a place come from the same frames, and sun glints that move between the shots do
not turn into green, magenta and blue dots.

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
- **Training JSON:** set *JSON type* to `training` on **HDR burst merge**, or convert a whole capture folder
  with **Training dataset**. The light's CCT comes from the *Light CCT* field or from `Test conditions.txt`
  (one line per capture, such as `IMG_20261221_083701 3500K HomeDepot_LED`); without either, the phone's
  estimate is used. `illuminant_cct_source` in the JSON says which, and `phone_illuminant_cct` always keeps
  the phone's value. The JSON also holds every readable DNG and EXIF tag, except the GPS position.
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
python scripts/hdr_burst_to_aiisp.py --mode training --cct 4100 IMG_1.dng IMG_2.dng IMG_3.dng --out-dir data/s24/hdr
python scripts/s24_dataset_to_aiisp.py DCIM/OpenCamera --out-dir data/s24/train
python scripts/dxo_deepprime_to_sensorsim.py deepprime_images.zip --out-dir data/dxo
```

`hdr_burst_to_aiisp.py` needs `dng_to_aiisp.py` in the same folder as the script. Run
`python scripts/hdr_burst_to_aiisp.py --info ...` first to check the burst's exposures.

## Notes

- The `hdr` and `output` values in the HDR JSON (`"burst"`, `"companded"`) are this project's
  own labels. They have not been checked against sensorsim's `record.py`, which is not in this repo.
