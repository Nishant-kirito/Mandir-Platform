# Mandir AI-to-CorelDRAW Production Platform

Converts a customer reference photograph of a wooden mandir into calibrated, production-ready cut files. The photo is read for **structure** (not traced): a **parametric, mirror-symmetric design** is fitted to it — plinth, drawers, counter, pillars, side bays and shelves, back jaali, valance, canopy, crown tiers, shikhar, doors / side panels drawn flat — with motifs (Om, peacock, Ganesha, bells, …) placed from a vector library. Outputs: a dimensioned design sheet (inches or mm), a layered `.dxf`, a CorelDRAW VBA macro, cut list, nested sheets, quote and a 3D preview. The earlier traced-parts workflow remains available.

## How it works

### Parametric design (default)
```
photo ─► background removal ─► depth (Depth Anything V2) ─► symmetry axis, surface orientation
      ─► doors / angled side panels: found from depth, unwarped flat (perspective rectification)
      ─► vertical stack from long horizontal board edges: plinth · drawer base · counter · body · canopy · crown tiers · shikhar
      ─► across the body from long vertical edges folded about the axis: pillars · side bays (+ shelves) · back panel
      ─► what is on each (flattened) board: CLIP ViT-L/14 zero-shot → pattern (lattice, mandala, plain) + motif
      ─► DesignParams ─► template (mirror-exact) ─► sheet SVG/DXF, production DXF, 3D model, cut list, nesting, quote
```
- **Design tab** (tab 1) – every parameter can be edited (in mm or inches) with a live sheet preview; *Save design* re-renders all outputs. *Reset to photo fit* restores the fitted values. *What we read from your photo* lists each decision with its evidence and confidence, plus an overlay of the structure found on the photo.
- **Reading carved / inlaid mandirs** – where carving hides board edges, the body layout comes from **depth**: boards standing forward (outer and inner pillars, the valance) versus recesses (side niches, back panel), folded about the symmetry axis. The valance arch is where the opening steps back; the crown is read from the outline's width profile (constant-width bands = tiers, steady widening = shikhar, a broad top on a cornice = arched **crest**). Side walls that splay in to a narrower back panel are measured from depth and drawn flat. A mostly white mandir gets the white marble / Corian look in 3D.
- **Symmetric by construction** – paired boards (pillars, bays, shelves, finials, doors) are built once and mirrored; asymmetric motifs (peacocks) face inwards on mirrored doors.
- **Angled photos → flat parts** – doors swung open and side panels at an angle are detected from depth, unwarped to front-on and drawn flat beside the elevation (as in a shop drawing); in 3D they swing open on their hinges.
- **Motif library** (`app/design/motifs.py`) – Om (outline from Noto Sans Devanagari, SIL OFL — see `app/design/assets/NOTICE.txt`), swastika, Ganesha, peacock, kalash, lotus, bell; jaali patterns: square / diamond / floral lattice and lotus-petal mandala. Cut-outs are **CNC-safe**: islands (eyes, letter counters) are tied to the board with bridges, and webs between apertures are at least `max(8 mm, 0.45 × board)`.
- **Jaali traced from the photo** (`app/design/trace.py`) – each board's own jaali replaces the library pattern when it can be read reliably: the web centrelines are traced, the better-seen half is mirrored onto the other (so the left matches the right), a centre medallion is kept for the motif, and the measured bar width is used (≥ 3 mm). A motif on a plain board (e.g. a mandala round an Om) keeps its place and proportions. Fine repeating lattices (crown tiers) are measured instead: the repeat vectors and the unit-cell aperture are averaged over the whole strip, then tiled. Boards too blurred or oblique to trace keep the recognised pattern and the evidence asks for a **close-up**; uploaded close-ups are registered to the board and traced at full resolution. Pick *Traced from photo* / *Measured repeat* / a library pattern per board in the Design tab.
- **One-piece parts** – components that must be cut from one sheet share a group (pillars + valance arch = the front frame) and are merged into one cut piece in the cut list, nesting and DXF instead of being cut separately and joined.
- **Which source drives the outputs** – `JobResult.source` is `design` or `trace`. Saving the design selects `design`; saving traced parts selects `trace`; `PUT /jobs/{id}/source` switches explicitly.
- **Limits** – the fitter reads board edges, so very ornate carved marble (edges hidden by carving everywhere) yields only a basic shell; build those from the Design tab or use traced parts. The centre niche box / centre shelf of wall units are not modelled yet.

```
GET  /jobs/{id}/design                     fitted parameters, evidence, components, sheet + overlay URLs
POST /jobs/{id}/design/preview?units=in    sheet SVG for unsaved parameters (live editing)
PUT  /jobs/{id}/design                     save parameters → new revision; design drives every output
GET  /jobs/{id}/design/sheet?units=in|mm&format=svg|dxf   dimensioned design sheet
PUT  /jobs/{id}/source                     {"source": "design" | "trace"}
```

### Traced parts
```
upload ─► POST /jobs (202) ─► job queue ─► detect parts ─► render ─► artifacts (DXF, macro, SVG, source.jpg)
                                              │               ▲
       review in the editor ─► POST /jobs/{id}/parts/segment  (click → new part)
                               POST /jobs/{id}/parts/merge    (group selected parts)
                               POST /jobs/{id}/parts/outline  (preview a shape change)
                               PUT  /jobs/{id}/parts          (save) ─┘  → new revision, no re-segmentation
       2D drawing / 3D preview ◄── GET /jobs/{id}/model   (calibrated mm geometry + real cut pieces of the latest revision)
       sheets & quote          ◄── POST /jobs/{id}/nesting (nesting, CNC checks, quote; writes nested_sheets.dxf)
```

1. **Background removal** – two salient-object models (U²-Net + IS-Net, ONNX, auto-downloaded to `~/.cache/mandir` on first use, ~350 MB) are combined into one filled silhouette of the mandir. Walls, curtains and floor are excluded from part detection, motif extraction and calibration; the silhouette's bounding box is the default **mandir frame**. Set `MANDIR_BACKGROUND_REMOVAL=false` to skip it.
2. **Part detection** – SAM is prompted with a point grid inside the silhouette only (image embedding computed once, at up to 1024 px). All three of SAM's nested masks per point (detail / part / whole) are kept, near-duplicates removed at low resolution, and each mask scored by predicted IoU × stability. The quality bar is size-aware: ornate large structures naturally score lower than small plain ones.
3. **Coalescing** – finest non-overlapping parts win; a coarse mask that finer parts mostly explain contributes only its uncovered remainder. Touching fragments of the same material (Lab colour) and a long shared border are merged **best pair first**, and a merge is accepted only if the result stays compact and reasonably sized, so a white marble mandir does not collapse into one blob. Oversized regions are decomposed with the finer candidates inside them and split at thin necks; large uncovered parts of the silhouette become parts, so nothing is silently lost.
4. **Labelling** – position, proportions, colour and brightness give a draft label: `crown`, `pillar`, `shelf`, `counter_top`, `drawer_front`, `back_panel`, `jaali_insert`, `panel`, **`ornament`** (separate carved/painted figure: peacock, elephant, bell — distinctly coloured and irregular), or `opening` (a lit, plain recess clearly brighter than the mandir). Pieces inside a larger part are kept as ornaments when their colour differs and dropped as relief carving when it matches.
5. **Shape regularization** – traced outlines are replaced by the shapes furniture is actually made of: thin slivers are removed, then each part is fitted as a rectangle, circle/ellipse, **curved outline** (corner-preserving fit: straight runs stay straight, arcs become true circular arcs, free curves such as scalloped arches and peacocks stay smooth) or straight-edged polygon (the label biases the choice, e.g. pillars and shelves prefer rectangles despite perspective taper). Nearly coincident rectangle edges are snapped together so shelves meet pillars and drawers line up. Jaali holes are fitted as ellipses or smoothed with Chaikin corner-cutting. The raw trace is kept, so the fit can be changed later.
6. **Review & correct** (*Trace parts* tab) – parts are grouped into tabs by type and overlaid on the photo. Select a part to drag it, drag its handles (rectangle/ellipse) or corners (polygons) to match the photo — edges snap to neighbouring parts (hold <kbd>Alt</kbd> to skip), arrow keys nudge, and width/height can be typed in mm. Hand-adjusted parts are saved with shape `custom` and used exactly as drawn (never auto-snapped); **Reset outline** restores the detected trace. Shift/⌘-click selects several to group or remove; **+ Add missing part** outlines something missed with one click; **✎ Draw part** traces a missed part by hand (drag around it; the stroke is cleaned up into straight edges, arcs or a rectangle); **✂ Split** cuts the selected part along a line dragged across it; a grouped part remembers its pieces and can be **ungrouped**; <kbd>⌘Z</kbd> undoes.
   - **2D drawing** (tab 2) – pan/zoom drawing of the DXF content with layer toggles, overall dimensions and hover sizes; switch between front elevation and full cut sheet.
   - **3D preview** (tab 3) – Three.js model: front parts extruded by type, jaali cut through the insert with a backlight, cabinet body from the dimensions; orbit, preset views and "save image for customer".
   - **3D preview** also offers teak / sheesham / rosewood / walnut finishes, a *showroom lighting* mode (LED coves under shelves and crown, backlit jaali) and a `.glb` export for Blender / SketchUp / Fusion.
   - **Sheets & quote** (tab 4) – parts are nested onto stock sheets (8×4 ft by default) with a cutter-sized gap, rotation optional. Shows sheet utilisation, a price estimate (sheets + CNC time from cut length × passes + finishing + margin; shop rates are saved in the browser), CNC readiness checks (closed loops, jaali apertures smaller than the cutter, oversize parts, jaali outside any part) and a **nested DXF** for the CNC.
   - **Export** (tab 5) – downloads, cut list (CSV) and CorelDRAW instructions.

### Cut pieces vs. elevation
The front photo only shows a shelf or counter top as its thin front edge. The cut list, nesting and quote therefore use real boards: shelves are `width × 0.6·depth`, counter tops `width × depth`, other front parts use their elevation outline (with jaali apertures as holes), plus the carcass panels.

### CNC workflow
**Built-in toolpaths & G-code** (*Sheets & quote → CNC toolpaths & G-code*, `POST /jobs/{id}/toolpaths`): for each nested sheet, one program per tool so routers without a tool changer just swap bits, run in order:
1. carving pockets (`CARVING`) with the carving bit — concentric offsets to the carving depth;
2. jaali **inside profiles** (`JAALI_VECTORS`) with the end mill, full depth in several passes;
3. parts **outside profiles** (`CUT_LINES`), full depth + breakthrough, with **holding tabs** on the final passes.

Cutter compensation is applied (the cutter centre runs one radius outside parts / inside apertures), conventional or climb direction, apertures narrower than the cutter are reported instead of gouged. Output: `gcode.zip` with `.nc` (GRBL / generic) or `.tap` (Mach3/4) files and `SETUP.txt` (zero point — X0 Y0 front-left corner of the sheet, Z0 top of material — tools, feeds, run order, times). Toolpaths are previewed on the sheets. Machine settings (controller, spindle, plunge feed, safe height, carving bit/depth, tabs) are saved with the shop settings.

**Using your own CAM instead**: `nested_sheets.dxf` (mm): `SHEET` = stock outline, `CUT_LINES` → 2D Profile, outside, full depth + tabs; `JAALI_VECTORS` → 2D Profile, inside (V-carve for apertures smaller than the cutter); `CARVING` → V-carve / pocket; `ENGRAVING` = part names. All contours are closed `LWPOLYLINE`s, ready for ArtCAM / Vectric Aspire without rescaling.
7. **Export** – front elevation from the cut parts plus flat carcass parts from the dimensions (the photo only shows the front): `mandir_production_ready.dxf` (mm; layers `CUT_LINES`, `JAALI_VECTORS`, `ENGRAVING`), `import_macro.bas`, `preview.svg`.

### Photos
- **Front photo(s)** (required): one straight-on shot, or several overlapping partial shots (~40% overlap) stitched with OpenCV's planar stitcher; if stitching fails the first photo is used and a warning is shown.
- **Side photo** (optional): gives a depth estimate; the editor offers a one-click "use this depth".
- **Close-ups** (optional): registered to the front photo (SIFT + RANSAC homography); their sharper jaali/carving contours replace the front's in that region.

### Jaali vs carving
- **Cut-through jaali** (`JAALI_VECTORS`): motifs inside a part labelled `jaali_insert` (auto-labelled only when the motif looks see-through).
- **Carving / inlay** (`CARVING`): every other motif, exported for V-carving/engraving and trimmed to its part.

### Mandir frame, size & units
The **Mandir frame** is the rectangle on the photo that the entered width × height refer to (defaults to the background-removed silhouette); drag it in the editor to adjust. Size and board thickness can be corrected after upload in **Project size**. All lengths can be shown and entered in **mm or inches** (header toggle; inches to the nearest ⅛″).

### Materials & quote
The **Supplier profile** (header button) holds everything shop-specific, saved per browser: **Material prices** — per material type (teak veneer ply, BWP plywood, MDF, **Corian** solid surface on 3660 × 760 mm sheets, solid wood, or your own types), one row per thickness with sheet size and price (₹/m² shown); **Rates & margin**; **Machine & G-code**. *Sheets & quote* assigns a material per part type and optional per-part overrides. Pieces are nested per material; the quote lists each material's sheets and cost, CNC passes follow each material's thickness, and carving is priced as one V-carve pass.

## Project structure
```text
backend/
  main.py                    # entry point (python main.py)
  app/
    main.py                  # app factory: settings, CORS, logging, job service
    api/routes.py            # /jobs, /jobs/{id}, /jobs/{id}/artifacts/{name}, /health
    core/config.py           # settings (env vars prefixed MANDIR_)
    core/logging.py          # JSON logs + X-Request-ID middleware
    schemas.py               # Pydantic request/response models (source of the API contract)
    pipeline/                # segmentation (SAM), parts (dedupe/labels), regularize (clean shapes, snapping, merge),
                             # vectorize (jaali), calibration,
                             # geometry, export/{dxf,svg,coreldraw}, run (detect + render)
    services/jobs.py         # in-process job queue (swap for Redis/arq to scale out)
    services/storage.py      # per-job artifact folders with whitelisted downloads
    pipeline/nesting.py      # cut pieces, MaxRects sheet nesting
    pipeline/quote.py        # per-material nesting, CNC checks, quote
    pipeline/cam.py          # toolpaths (pockets, inside/outside profiles, tabs) and G-code posts (GRBL, Mach3)
    pipeline/scene.py        # depth (Depth Anything V2 Small, ONNX), object mask, symmetry axis, surface orientation
    pipeline/planes.py       # quads of angled boards, true width, rectification to flat
    design/fit.py            # photo → DesignParams (structure lines, doors, drawers, bays, recognition) + evidence
    design/template.py       # DesignParams → boards (mirror-exact), dimensions
    design/motifs.py         # vector motif library (+ CNC bridges); assets/om.json (OFL)
    design/patterns.py       # lattice and mandala fills
    design/library.py        # matches photo panels to the workshop design library (design-library/index.json)
    design/recognize.py      # CLIP zero-shot motif / pattern recognition
    design/sheet.py          # dimensioned sheet SVG / DXF (inches or mm)
    design/build_model.py    # design → 3D model geometry, cut pieces, production DXF layout
  scripts/export_openapi.py  # writes openapi.json for the frontend type generator
  tests/                     # pytest suite (uses a fake segmenter; no model download)
frontend/
  src/app/page.tsx           # dashboard
  src/components/            # UploadView, ProcessingView, Workspace (tabs), DesignPanel, PartEditor, Drawing2D, Viewer3D, ExportPanel, ui/
  src/hooks/useJob.ts        # submit + poll job status
  src/lib/api.ts             # typed API client (NEXT_PUBLIC_API_URL)
  src/lib/units.ts           # mm / inch preference and formatting
  src/lib/shop.ts            # shop settings: materials, assignments, rates
  src/lib/api-types.ts       # generated from backend/openapi.json
docker-compose.yml
```

## Web pages
The frontend opens on a chooser: **`/mandirs`** (Mandir Studio, everything described above) and **`/signs`** (Sign Studio).

Sign Studio runs entirely in the browser; it does not need the backend. Mark a rectangle on a storefront photo, enter its real size, add text (a self-hosted library of about 300 open fonts, or an uploaded TTF/OTF), a logo, or a sign rebuilt from a photo of it, and print a one-page proof with day and night mockups and a dimensioned drawing. The proof page also gives workshop files: the letter faces as real-size SVG and DXF outlines (text converted, overlaps joined). Words in the picture are read in the browser (PaddleOCR models, about 20 MB in `public/sign-reader`, refreshed with `node scripts/fetch-sign-reader.mjs`), and library fonts are fitted over the photo to find the letters, camera angle and closest font, so glow and shadows are not traced. Pictures (PNG/JPG) are straightened and rebuilt as shapes, never placed as they are; tilted SVG logos are straightened. Code: `frontend/src/lib/signs/` (wall geometry, artwork, rendering), `frontend/src/components/signs/`, `frontend/src/app/signs/`. Signs and uploaded fonts are not saved between visits. The font library is refreshed with `node scripts/fetch-sign-fonts.mjs` (licences: `public/sign-fonts/LICENSES.txt`).

## Running locally

### Backend
```bash
cd backend
conda env create -f environment.yml      # or: conda activate <env> && pip install -r requirements-dev.txt
conda activate mandir
cp .env.example .env                     # optional
python main.py                           # http://localhost:8000, docs at /docs
```
The models download on first start and are warmed up in the background; jobs submitted meanwhile simply queue: SAM (~375 MB), background removal (~350 MB), Depth Anything V2 Small (~100 MB, Apache-2.0) and CLIP ViT-L/14 (~1.7 GB, MIT). Set `MANDIR_RECOGNITION=false` / `MANDIR_DEPTH_ESTIMATION=false` to run without them (motifs then default, angled doors are not detected). Set `MANDIR_RELOAD=true` for auto-reload during development.

### Frontend
```bash
cd frontend
cp .env.example .env.local               # set NEXT_PUBLIC_API_URL if the API isn't on localhost:8000
npm install
npm run dev                              # http://localhost:3000
```

### Docker
```bash
docker compose up --build                # web on :3000, api on :8000
```

## Development

- **Tests:** `cd backend && python -m pytest`
- **API types:** after changing `app/schemas.py` or routes, run
  `python backend/scripts/export_openapi.py && (cd frontend && npm run gen:api)`.
- **Regression gate:** `backend/tests/golden/` holds real jobs frozen (photo, traced parts, fitted design). `tests/test_golden.py`
  rebuilds each design with the current code and fails if the render-compare score (outline, detail, traced parts used,
  symmetry) drops, or a rule breaks: back panel never mirrored, exactly one Om, no overlapping cuts. When a change is *meant*
  to move the numbers, check them and run `python backend/scripts/update_golden_baseline.py`. Add a photo with
  `python backend/scripts/make_golden.py <job_dir> <name>`. It guards the design code, not the detection models (re-trace and
  re-freeze for those). Score any job: `python backend/scripts/score_job.py output/jobs/<id> --write`.

## Using the output in CorelDRAW

1. Download the DXF and `import_macro.bas` from the dashboard.
2. In CorelDRAW: *Tools → Scripts → Script Editor*, then *File → Import File…* and choose `import_macro.bas`.
3. Run `ImportMandirProductionFiles` and enter the full path of the downloaded DXF. A new millimetre document is created with the DXF layers imported.

## Configuration

Key settings (`MANDIR_` env vars; see `backend/app/core/config.py`): `CORS_ORIGINS`, `MAX_UPLOAD_BYTES`, `ALLOWED_CONTENT_TYPES`, `SAM_MODEL_ID`, `SAM_GRID`, `SAM_MIN_IOU_SCORE`, `MAX_JAALI_PATHS`, `MIN_JAALI_AREA_MM2`, `JOB_WORKERS`, `MAX_JOBS_RETAINED`, `OUTPUT_DIR`, `DEPTH_ESTIMATION`, `RECOGNITION`, `CLIP_MODEL_ID`, `DEFAULT_SOURCE` (`design` or `trace`).
