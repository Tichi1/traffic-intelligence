# Labeling rules for route5-crops (v5)

1. Box every vehicle you can recognise, even small and far away.
2. Mark every vehicle, inside or outside the counting polygons. The polygon filter is done by the code.
3. Night: a pair of headlights or taillights on the road is a vehicle. Box the lights plus the body you can infer.
4. A single strong light on a lane that moves between frames of the same clip is a vehicle (box it the size of a car).
   Fixed lights (street lights, signs) are not.
5. Cut-off vehicles (frame edge, wall): box them if at least ~1/3 is visible.
6. Reflections (wet road, lens glare, street lights) are not vehicles.
7. If a frame is too blurry or dark to decide, delete it. Do not guess.
8. Classes: car, truck (trucks, large pickups, delivery vans), bus. When unsure between car and truck, use car.
9. Night crops of I-97 and MD 202 have a black night mask: ignore the black area.