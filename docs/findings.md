## How quality is measured
IoU $=|P\cap G|/|P\cup G|$ and Dice $=2|P\cap G|/(|P|+|G|)$, pooled over all test pixels so tiny regions do not swing
the score. Boundary F-score compares mask outlines within a small tolerance, because IoU barely notices ragged edges.
Unlabeled pixels are left out of IoU and Dice.

## What the experiments showed
- **Learning matters more than layout or colour.** GrabCut is about as good as the position prior on IoU (better on
  wall, slightly worse on floor), though its edges are much better. Colour cannot tell a wall from a ceiling or a floor from a table.
- **Resolution:** 256 px beat both 192 and 384 on IoU. The network was trained on 160 px crops, so at 384 objects appear
  at a scale it saw less often. More pixels was not better.
- **Test-time augmentation** added about 0.01 IoU for roughly 50% more time.
- **The guided filter did not earn its cost:** IoU barely moved and boundary F fell slightly.
- The demo uses 256 px with guided filter and augmentation. That variant was picked from the table above, so its
  score is slightly optimistic.

## Why the worst cases fail
- **Rare layouts or viewpoints** (escalator seen from above): stripes in the lower half are taken for floor.
- **A large foreground object** (wooden bar counter) with unusual framing leaves little floor context.
- **Ambiguous planes** (shooting range): the low-textured floor and back wall look alike.
- **Outdoor scenes that pass the interior filter** (rock garden): gravel is not indoor `floor` in the labels' sense.
- **Openings and glass** (open doorway onto foliage): what is seen through an opening gets labelled wall.
- **Rugs** are a separate class in ADE20K, so they are usually left out of `floor`.

## The sample lounge image
On my one hand-provided reference: wall IoU 0.74 (recall 1.00, precision 0.74) and floor IoU 0.83 (recall 0.84,
precision 0.98). The wall mask spills onto the sofa and dark slatted panels; the floor mask misses most of the rug.

## Limitations and next steps
Scores are well below large pretrained models: 539k parameters and about 7.6k images limit context understanding.
Thin furniture legs and fine boundaries are rough. Next: more data (SUN RGB-D, full ADE20K), train at higher
resolution, an edge-weighted loss, and estimating the room's vanishing points to constrain where walls meet floors.
For memory, most of the footprint is likely the PyTorch runtime itself, so ONNX export would be the next optimisation.
