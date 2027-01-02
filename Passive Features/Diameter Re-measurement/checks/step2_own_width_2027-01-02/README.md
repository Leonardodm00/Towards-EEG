# Step 2 with a width in focus of each node's own (D-296): checks for the plan

| Date | Change |
|---|---|
| 2027-01-02, 16:55 | First check: how the own width is carried beyond the last knot. |

## Beyond the last knot: re-anchored knots with the line's slope kept (A), or the variance added at every defocus (B)

`beyond_last_knot.py` -> `output_beyond_last_knot.txt` **[run, 2027-01-02]**. Configuration: common table 0.080 um in focus, knots 0.217, 0.244, 0.453 um
(the 16 rendered twins of `checks/step2_focus_width_2027-01-02/`), slopes 0.30 and 0.45 um per um chosen for illustration (not fitted), own widths 0.122,
0.238, 0.356 um (5 %, median, 95 % of the 53 near nodes of the working sheet, which is not the final list, D-295).

- The two forms agree up to the last knot (asserted at 0.84 um) and differ beyond it: A is wider than B at every far plane.
- At 1.12 to 4.48 um of defocus A is wider by 1.3 to 2.7 % for the median own width and by 2.4 to 5.6 % for the 95 % one; by 0.3 to 0.5 % for the 5 % one.
- Not checked: the effect on the fitted slope (it needs the far twins rendered); any table other than the one above.

Consequence proposed in the plan, not applied: step 2 evaluates a twin with form B, inside the evaluation itself (Blocks 54 and 57).
