# Baseline: design vs photo (render-compare), before the scene-graph work

Measured with `python scripts/score_job.py output/jobs/<id>` on 2026-11-19. Outline = silhouette overlap, detail = share of the
photo's edges that have a design cut/carve line within 4 px, used = area-weighted share of traced parts the design really uses.

| job | outline | detail | parts used | weakest band (outline / detail) |
|---|---|---|---|---|
| 088a2329 | 0.77 | 0.04 | 0.07 | top 0.72 / 0.00 |
| 0f8c607f | 0.92 | 0.41 | 0.55 | top 0.91 / 0.04 |
| 08182d69 | 0.94 | 0.42 | 0.86 | top 0.88 / 0.39 |
| 044d7567 | 0.99 | 0.54 | 0.49 | top 1.00 / 0.33 |
| 1ff4422e (carved crown) | 0.87 | 0.15 | 0.65 | top 0.69 / 0.02 |
| 521c0ec6 (feather) | 0.94 | 0.33 | 0.74 | top 0.95 / 0.23 |
| 2ba02208 (cabinet) | 0.77 | 0.32 | 0.39 | top 0.56 / 0.12 |
| 9d910716 (marble) | 0.92 | 0.37 | 0.58 | top 0.81 / 0.26 |

Reading: outlines are mostly fine (the template fills the silhouette). Detail is the gap: the median job keeps about a third of
the photo's edges, and the crown band is the worst. Targets for the scene-graph work: detail recall > 0.6, parts used > 0.85.

## After: crown space reserved + traced parts become boards (same jobs, `--fresh`)

| job | detail before → after | parts used before → after | outline before → after |
|---|---|---|---|
| 088a2329 | 0.04 → 0.46 | 0.07 → 0.46 | 0.77 → 0.79 |
| 0f8c607f | 0.41 → 0.56 | 0.55 → 0.74 | 0.92 → 0.92 |
| 08182d69 | 0.42 → 0.46 | 0.86 → 0.90 | 0.94 → 0.94 |
| 044d7567 | 0.54 → 0.59 | 0.49 → 0.51 | 0.99 → 0.99 |
| 1ff4422e (carved crown) | 0.15 → 0.39 | 0.65 → 0.83 | 0.87 → 0.94 |
| 521c0ec6 (feather) | 0.33 → 0.59 | 0.74 → 0.92 | 0.94 → 0.95 |
| 2ba02208 (cabinet) | 0.32 → 0.34 | 0.39 → 0.68 | 0.77 → 0.77 |
| 9d910716 (marble) | 0.37 → 0.52 | 0.58 → 0.84 | 0.92 → 0.92 |

Still short of the targets (detail > 0.6, parts used > 0.85): pierced valance lace (ignored as "relief"), the sloped canopy,
the back-panel medallion, and the cabinet's wall arch / lamp that inflate its silhouette.
