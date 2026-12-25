# Diagnostics

Measurements written to `result.json` next to the CAD Score. None of them is
weighted into it. They work on BREP faces, after merging neighbours that lie on
the same surface, so the feature tree and the exporting kernel do not matter.

## Feature match (`feature_metrics`)

Shape similarity weighs by area and volume: on the audit plate, leaving out a
20 x 20 x 6 mm blind pocket costs under 0.01 CAD Score. Interface match sees it
only if someone authored a region for it. Feature match counts each face once.

A reference face is **present** when 90% of it lies on the candidate, within 0.1%
of the part diagonal and 20° of normal. The score is

$$
\frac{\text{reference faces present}}{\text{reference faces} + \text{surplus candidate faces}}
$$

`missing` and `extra` list the faces that broke it, by type, area and centre.

## Interface deviation (`interface_metrics.contexts.*.deviation`)

The mating surface of each keep-in or keep-out region is compared to the candidate
directly, and the error is split into:

- `size_error`: uniform offset, on the width of the feature (mm, positive is larger).
- `position_error`: rigid shift from the specified place (mm).

`iso_2768` is the tightest ISO 2768-1 class (`f`, `m`, `c`, `v`) that admits the
size error, or `null`. It says nothing about position, for which the drawing's
own tolerance applies. `nominal` is four times the region's volume over its mating
area: the diameter for a cylinder, an effective width for anything else.
On a feature that wraps only part of the way around, size and position cannot
always be told apart, and the split is the smallest one that explains the error.

## Edit match (`edit_metrics.local`)

For editing samples. `achieved` asks whether the faces that the edit adds are there
and the ones it removes are gone (the lower of the two shares). `preserved` asks
whether every other face survived. The score is their product, so returning the
input unchanged scores 0 without a precomputed baseline.

It is strict by design: a changed dimension that misses its target by more than
the face tolerance is not achieved. An edit that changes no face by more than
that tolerance cannot be scored and is reported in `metric_errors`.

Code: [`feature_match.py`](../../src/cadgenbench/eval/feature_match.py),
[`interface_deviation.py`](../../src/cadgenbench/eval/interface_deviation.py),
[`edit_match.py`](../../src/cadgenbench/eval/edit_match.py)
