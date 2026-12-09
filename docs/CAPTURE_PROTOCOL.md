# Capture protocol for higher-fidelity scans (and no fragmented reconstructions)

What went wrong in the scans so far, and the procedure that prevents each failure. Follow this before shooting;
the processing side (docs/WORKFLOW.md) cannot recover information the photos don't contain.

## Lessons from the four scans so far

| Scan | Failure | Cause | Fix in this protocol |
|---|---|---|---|
| Book (RealityScan) | first attempt unusable | glossy cover, few features | §2 surface prep |
| Pencil (COLMAP) | ±1 mm width error on a 6.35 mm object | object only 20–40 px wide (photos shrunk to 1600 px), shaded half dark | §3 framing, §4 lighting, process at full res |
| Joy-Con | back unseen; ±1.5 mm outline noise; blanket bled into texture | lay on a soft ribbed blanket, single face-up pass | §1 base, §5 two passes |
| Joy-Con | clean (pre-powder) photos unusable | object moved between sessions | §5 never move the object within a pass |
| All | scale had to come from a spec (6.35 mm, 102 mm) | nothing of known size in frame | §1 scale reference |

"Fragments" = COLMAP splits the photos into several unconnected models (or registers only part of them).
It happens when consecutive photos overlap too little, when the view jumps (e.g. lens switch, big height change),
or when the object's surface has too few distinct features. §3 and §6 prevent and detect it.

## 1. Set-up
- **Hard, flat, matte, textured base**: newspaper, a printed random-dot sheet, or a cutting mat. Never a blanket or
  cloth (object sinks/tilts, fibres pollute the edge). The base's texture anchors camera poses.
- **Scale reference in every shot**: a printed ArUco/ChArUco board or a steel ruler lying on the base, not touching
  the object. Gives true scale (no spec assumptions) and a check of it.
- Clear the background of reflective/moving things (screens, people, pets).

## 2. Surface prep (glossy / uniform / dark objects)
- Thin, even matte layer: foot powder dabbed with a sock (as done), or better a scanning spray (e.g. AESUB) that
  sublimates. Uneven powder streaks become bumps and texture blotches (seen on the Joy-Con).
- Or: small removable dot stickers / painter's-tape dots on large plain areas.
- Shoot an **untreated colour pass first** without moving the object (§5) if you want clean texture.

## 3. Camera settings and framing
- Phone main (1x) lens only. **Do not let the phone switch to 2x/macro** (the Joy-Con set mixed focal lengths).
  Lock focus/exposure (long-press on iPhone: AE/AF LOCK). HDR, Portrait, Live Photo off. Flash off.
- Keep full resolution; process at full resolution on Oscar (`MAX_PX=4032`).
- Object should fill **≥ 50 % of the frame** in the close rings; slender objects (pencil) need dedicated close-ups along
  their length so the object is hundreds of px wide, not 30.
- **Overlap ≥ 70 %** between consecutive shots: step ~10° around the object.

## 4. Lighting
- Diffuse and even: overcast window light, or two lamps on opposite sides bounced off a wall/ceiling. No hard shadows;
  the shaded half of the pencil was the worst-measured part.
- Don't move lights between passes.

## 5. Shot plan (per pass, ~150 photos)
1. Ring at ~15° elevation, 36 shots (every 10°)
2. Ring at ~40°, 36 shots
3. Ring at ~70°, 24 shots
4. 5–10 straight-down shots
5. Close-up ring(s) on small features (buttons, tips, edges), still ≥ 70 % overlap with neighbours
6. Transitions: a few shots *between* rings so heights connect (prevents the rings becoming separate fragments)

**Two-sided objects** (anything whose underside matters): do pass A, then flip the object **onto the same base** and do
pass B. Within a pass the object must not move relative to the base. Processing reconstructs both passes with
object-only masks so features on the object (not the base) tie the passes together; dots/powder on the object are
what make that work. Alternative: stand the object on 3 thin pins (push-pins in cork) so one pass sees almost all sides.

## 6. Check before you pack up (5 minutes)
- Upload the photos and run the quick preview (`MAX_PX=1200 python3 sfm.py ...` on an Oscar batch node, ~5–10 min).
- Accept when: **one model, ≥ 95 % of photos registered, mean reprojection error < 1.5 px**.
- If it fragments: add bridging photos between the parts that didn't connect (the log lists which images are in which
  model), and re-run. Much cheaper than reshooting later after the set-up is gone.

## 7. Record
- Object name, mass (kitchen scale), two caliper measurements (longest dimension + one other) as ground truth.
- Note the base/scale board used. Put these in `objects/<name>/source/capture.json`.
