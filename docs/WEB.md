# A splat on a web page

Choose **Web splat (.sog)** under **To** in New run (`--enable sog` in a terminal); **+** adds it to the other outputs.
`sog/splat.sog` is the same scene as `train/splat.ply`, about 15 times smaller. For a splat you already have, choose From
*Splat (.ply)* (`pipelines/convert_ply.toml`).

- **Just look at it:** drag the file into the [SuperSplat editor](https://superspl.at/editor).
- **On your own page:** PlayCanvas' free [SuperSplat viewer](https://github.com/playcanvas/supersplat-viewer) (MIT) is a ready
  web page. Put its `public` folder on a web server and open `index.html?content=splat.sog&settings=settings.json`
  (its README describes `settings.json`).

## Walk around in it

Add **Mesh (.glb)** under **To** as well and put `&collision=mesh.glb` at the end of the address. The viewer then offers a walk
mode: you stand on the floor, and walls and furniture stop you. Both files fit together as they are, nothing has to be
turned.

- The viewer's person is 1.5 m tall, so the scene needs its real size. A sensor rig or headset measures in metres. For
  a video enter `camera_height` in the step `mesh`; the `.sog` then gets the same size as the mesh.
- The viewer offers walking only in scenes of at least 5 x 5 m.
- Holes in the mesh are holes in the floor. [UNITY.md](UNITY.md#what-to-expect) says what to expect from the mesh.
