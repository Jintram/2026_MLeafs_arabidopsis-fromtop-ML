
### Repository summary

- Purpose: segment Arabidopsis rosettes (top view, 4×4 trays, LemnaTec) from RGB with a U-Net (Cheeky-cells), then quantify per plant: area, green/yellow tissue, bacterial luminescence (ES camera).
- Phases 1–3 (annotate/train/segment): `pipelineclean_phase{1,2,3}_*.py`, using `cheeky_cells` orchestrators. Phase 4 (postprocessing): package `arafromtop/` + runner `pipelineclean_phase4_postprocessing.py`.
- `dev/` holds prototypes and old files kept for reference (old files in `dev/legacy/`); not imported. `dev/advanced/` and `dev/helpers/` hold helper scripts (e.g. `making_seeds.py`).
- Data live outside the repo (`~/Data_UVA/2026_02_araplants_highthroughput/`). RGB is 4112×3008 RGBA; ES is 2048×2048 8-bit grey (R=G=B); pairs are matched by `TopRGB` ↔ `TopES` in the filename.
- `*_seg.npz`: key `img_pred_lbls` (0 bg, 1 soil, 2 plant); don't load `prepr_info` (object array).
- `calibration_data/seedmask_positions.png` (8-bit grey, editable in Fiji): labels 1..16 = fixed tray positions, named A1..D4 in `seedmask_positions.csv` (old `.npz` in `dev/legacy/`).
- ES PNGs are display exports (floor 2, clipped, gamma tag, no raw data) → background = mode per image.
- Registration: projective ES→RGB transform from the 44-dot sheet in `calibration_data/`. Background/cutoff from the raw ES image; then warp the ES image once into the RGB frame (nearest neighbour, `order=0`) and do everything else there.
- Luminescent spots are split at the borders of the expanded plant ROIs; spots (or parts) outside them count as unassigned.
- Green/yellow tissue: HSV cutoffs from the config, applied within the plant mask (`ara_col.classify_hsv`).
- The old tool `../../_Forks_n_External/Digital_phenotyper_arabidopsis/` is illustrative only; its outputs are summarised in `journal/notes/digital_phenotyper_outputs_claude.md`.
- Log issues found in code/data concisely in `journal/notes/claude_issue_list.md`; progress notes are in `journal/readme.md`.

### Coding preferences

Adhere to standard good coding practices. Also adhere to the rules in this and the next
section (which have precedence over the general rules).

Simplicity and structure:

- Prefer the simplest solution that does the job. No flexibility, corrections or guards for
cases that don't occur, and no data structures that only serve one later step. If a fix
adds much code, first look for a simpler starting point.
- Use modular code, ideal functions are centered around
one idea, and a couple of lines up to a somehwat larger code block, don't write 
one-liner functions unless there's strong arguments (like the function
being used very often, or it contains a central assumption).
- Prefer a few named steps over one dense or clever line (e.g. `spot_mask` →
`spot_mask_byregion` → `spot_lbl`).
- Prefer explicit control flow over relying on fall-through (e.g. append in both
try and except); use `if`/`else` rather than a default that gets overwritten.
- Don't compute in `return` statements; assign the result to a descriptive 
variable first. Trivial returns are fine (e.g. `return hits[0] if hits else None`), as is
assembling a dict or tuple from ready variables.

Parameters:

- Parameter values live only in the config; functions get no defaults for them (a second
default is silently ignored or gets out of sync).
- Main step functions take `config4` itself (`classify_hsv`, `process_luminescence`),
smaller helpers take explicit arguments (`detect_spots`).

Imports and dependencies:

- Import modules, not functions, so call sites show where a function lives: 
`import skimage as sk` → `sk.measure.label(...)`; arafromtop submodules as 
`ara_cal`, `ara_col`, `ara_lum`, `ara_plant`, `ara_plot` (runner: `p4`).
- Do not add new dependencies without explicitly asking.
- Avoid OpenCV unless there is no reasonable alternative (calibration excepted).

### Style conventions

Naming:

- Names say what a variable is, with a type/kind prefix where useful: `list_`, `path_`,
`relpath_`, `dir_`, `img_`, `mask_`, `labelmask_`, `matrix_`, `pixels_` (flat list of the
pixel values within a mask); include directions (`matrix_lum_to_rgb`). Avoid
abbreviations (`tf`, `cfg`, `seeds`, `res`). Function names start with a verb
(`get_list_segfiles`). Configs carry their phase number (`config4`).
- Keep one name for the same data across functions and files.

Layout:

- Split code into topic-oriented "paragraphs", each 1-5 lines, or longer 
if really appropriate. Such paragraphs are headed by a comment explaining the
logic.
- Paragraphs may be a single line; every paragraph, also inside try/except or loops, gets
its own comment. Keep comments short and about *what* happens; put implementation
details and caveats in docstrings, `journal/notes/` or the issue list.
- For calls with several parameters, use keyword arguments, one or a few per line. Larger
dicts: one entry per line.
- Keep lines preferably under 100 characters.
- Keep code steppable in interactive (`# %%`) sessions: keep commented-out debug lines
(e.g. `# plt.imshow(mask)`, `# idx, item = 0, list_items[0]  # debug`), don't remove
existing ones. Debug lines and side notes may be indented one level below the line they
belong to; keep that.

Documentation:

- Function documentation between `""" """` should be very concise. Ideally 
one line, don't list all arguments to the function with a detailed description.
If a function is more complicated, or input arguments require explanation, 
this is ideally done within a couple of lines of text that mention the 
argument and its purpose.
- Every config field gets a short inline comment explaining it.
- Do not add type hints, docstrings, or comments to existing code that does not
  already have them, unless that is the task.
- Module docstrings state authorship (e.g. which Claude model wrote code); only the user
adds that code is human-checked.

### Working practices

- After renaming something or changing return values, search all callers, including dict
keys in strings (`lum_data["spot_lbl"]`) and code behind config switches
(`save_plant_pdfs`).
- When you write tests, add them to the directory `tests/`, and include a header
you authored the test.
