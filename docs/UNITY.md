# A splat with collisions in Unity

Add **Mesh (.glb)** under **To** in New run with **+** (`--enable mesh` in a terminal). The run then holds two
files that belong together:

| File | Job |
|---|---|
| `train/splat.ply` | how the scene looks |
| `mesh/mesh.glb` | an invisible surface for floors, walls and clicking; `mesh/mesh.json` has the scale |

## Real size

A sensor rig or headset measures in metres, so its scene has the right size. A video has no size of its own: enter how
high above the floor the camera was carried (Advanced, step `mesh`, `camera_height`, e.g. 1.6). Without it the mesh keeps
the size COLMAP happened to choose, and people and gravity in Unity will not fit it.

For a splat you already have, choose From *Splat (.ply)* (`pipelines/convert_ply.toml`). Give it the `cameras` too if you have
them: the mesh gets better, and `camera_height` works. Without them set `scale` in the step `mesh`.

## Into Unity

1. Install a splat plugin, e.g. [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) (it needs D3D12,
   Metal or Vulkan), and Unity's **glTFast** package (`com.unity.cloud.gltfast`).
2. Drag `mesh.glb` into the scene and leave it at position 0, rotation 0, scale 1.
3. Make a splat asset from `splat.ply` and give its object position **0, 0, 0**, rotation **0, 0, 0** and scale
   **s, -s, s**, where `s` is `scale` in `mesh.json` (1 for rigs and headsets). The minus is right: Unity's axes are
   left-handed, those of the files right-handed.
4. Add a **Mesh Collider** to the mesh object (Convex off) and switch its Mesh Renderer off.
5. If the glb is loaded while the program runs, define `GLTFAST_KEEP_MESH_DATA` in the project, or the collider gets no mesh.

These steps follow from the source code of both packages; other splat plugins may turn the axes differently. To check, leave
the Mesh Renderer on: walls of both have to coincide.

## What to expect

- The mesh is simple on purpose. Thin things (cables, rebar, leaves) and glass do not become good surfaces.
- Where no camera looked there is a hole, and things fall through. Only specks are closed, up to a tenth of the camera's height or ten cells across, whichever is less (`cell_m` in `mesh.json` is the size of a cell). Film the floor too, or put a plane under it.
- Loose bits are removed if they are small: less surface than a square of about a fifth of the camera's height, or of 14 cells, whichever is less. A table top or a roof that hangs free stays, and so does a larger floater in the splat, as an invisible obstacle. "Remove fog" and "Remove people and vehicles" help.
- `triangles` sets how fine the mesh is, `reach` how far from the cameras it goes.
