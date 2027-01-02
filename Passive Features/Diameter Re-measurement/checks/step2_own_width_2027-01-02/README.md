# Step 2 with a width in focus of each node's own (D-296): checks for the plan

| Date | Change |
|---|---|
| 2027-01-02, 16:55 | First check: how the own width is carried beyond the last knot. |
| 2027-01-02, 17:20 | After the user's two adjustments of 16:58 (one interpolation over both fields; the two sides of focus apart): the real widths on the two sides, and far knots against a straight far field. |

## Beyond the last knot: re-anchored knots with the line's slope kept (A), or the variance added at every defocus (B)

`beyond_last_knot.py` -> `output_beyond_last_knot.txt` **[run, 2027-01-02]**. Configuration: common table 0.080 um in focus, knots 0.217, 0.244, 0.453 um
(the 16 rendered twins of `checks/step2_focus_width_2027-01-02/`), slopes 0.30 and 0.45 um per um chosen for illustration (not fitted), own widths 0.122,
0.238, 0.356 um (5 %, median, 95 % of the 53 near nodes of the working sheet, which is not the final list, D-295).

- The two forms agree up to the last knot (asserted at 0.84 um) and differ beyond it: A is wider than B at every far plane.
- At 1.12 to 4.48 um of defocus A is wider by 1.3 to 2.7 % for the median own width and by 2.4 to 5.6 % for the 95 % one; by 0.3 to 0.5 % for the 5 % one.
- Not checked: the effect on the fitted slope (it needs the far twins rendered); any table other than the one above.

Consequence proposed in the plan, not applied: step 2 evaluates a twin with form B, inside the evaluation itself (Blocks 54 and 57).

## The two sides of the sharpest plane, on the real scans (the check "above/below" of procedure s.3.10, planned since October, not run before)

`two_sides.py table` -> `output_two_sides.txt`; figure `two_sides_of_focus.png` (`two_sides.py figure`, `figure_two_sides.py`) **[data inspected, 2027-01-02:
the scans files of 15 cells, 788 near and 225 far candidates]**. Model-free: the scans' squared core widths and dip depths, paired per node at j planes after
(higher plane index) and before the sharpest plane; medians over the nodes; intervals 5 to 95 % over 2000 resamplings of the cells. Which side lies deeper
in the tissue is not verified (`acquisition.light_direction`: NOT VERIFIED).

| Node set | 0.28 um | 0.56 um | 0.84 um |
|---|---|---|---|
| near nodes of the working sheet (55, 13 cells; not the final list, D-295) | +6 % (-8 to +19) | +1 % (-8 to +22) | -17 % (-32 to -1) |
| near candidates whose sharpest plane is also the narrowest and darkest (289) | +4 % (+1 to +6) | -4 % (-9 to +3) | -9 % (-25 to -2) |
| all near candidates (788) | +3 % (+2 to +5) | -3 % (-6 to +1) | -9 % (-18 to -3) |

(squared core width, median of after - before over the median level.)

- Near focus the sides differ, and the sign changes with distance: after the sharpest plane the profile is slightly wider at one plane and narrower at three.
  The dip is deeper after than before at the same distance: +2.9 grey levels of 32.2 at 0.84 um on the sheet's near nodes (+1.8 to +4.0); +1.2, +1.8, +2.0
  of 35.7, 30.8, 26.4 at one, two, three planes on the 289 (every interval above 0); on the sheet's 18 far nodes +3.4 to +6.3 of 59 to 41 up to 0.84 um,
  fading to nothing by about 2 um.
- Far field: on all 225 far candidates the profile is wider after than before from 2.5 um on, +6 to +16 % of the squared width (every interval above 0 but at
  2.80 um); on the sheet's 18 far nodes the point values there lie between +18 and -31 % and every interval holds 0; theirs exclude 0 only at 0.28 to 1.12 um (-11 to -29 %). So a far-field
  difference is not established on the nodes that would be used.
- The far field is straight in width: a line through the median width against distance from 1.12 to 4.48 um, the two sides together, leaves 0.014 um RMS on
  all far candidates (widths 0.81 to 2.09 um) and 0.029 um on the sheet's (0.69 to 1.82 um); its quadratic term is -0.007 and -0.008 um per um2. By side on
  all far candidates: 0.399 um/um after, 0.356 before.
- What this does not separate: near focus a difference between the sides and a shift of the node's depth by a fraction of a plane are nearly the same thing
  in these numbers (the sharpest plane is a whole plane; the sub-plane depths come from step 1's even growth curve). A fit with a table per side needs the origin
  convention of step 1's `origin_convention = "min_origin"`: the blur's minimum at the node's fitted depth.
- Means in place of medians (printed too) are carried by a few nodes with a wide profile on one side, above all among the 18 far nodes of the sheet.

## One curve over both fields: far knots against a straight far field

`two_sides.py knots` -> `output_far_knots.txt` **[run on data inspected, 2027-01-02]**. The real curve: the median squared core width by distance, two sides
together. A not-a-knot cubic spline through its values at 0.28, 0.56, 0.84 um and at a set of far knots is compared with the curve at the other plane
distances; beside it the far law as it is, a straight line in width from 0.84 um with one slope. Error as a width, RMS (largest), um:

| Far part | all 225 far candidates | the sheet's 18 far nodes |
|---|---|---|
| straight line, one slope | 0.016 (0.029) | 0.032 (0.061) |
| spline, far knots 2.24, 4.48 um | 0.021 (0.040) | 0.076 (0.156) |
| spline, far knots 1.68, 2.80, 4.48 um | 0.031 (0.046) | 0.049 (0.107) |
| spline, far knots 1.40, 2.24, 3.36, 4.48 um | 0.012 (0.017) | 0.028 (0.054) |
| spline, a far knot every two planes (7) | 0.016 (0.031) | 0.029 (0.055) |

- On these averages by distance the straight line with one slope does as well as a spline with four far knots and better than one with two or three.
- Limits: the widths are measured widths, not the kernel's blur (the twins fit that); a knot here is one value of the curve with its noise, whereas a knot of
  step 2 is fitted to every plane, so the table bounds from above what far knots can add; nothing here tests the near field or the junction beyond the line's
  misfit next to 0.84 um (largest error of the line: at 2.24 and 3.64 um, not at the junction).

Consequences proposed to the user, not applied: the two sides get tables of their own (three near knots and a slope each; D-297); the far field stays a straight
line per side unless the report's averages by distance show a curvature.
