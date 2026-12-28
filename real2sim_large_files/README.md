# real2sim large files

The large files for [`../real2sim/`](../real2sim/), stored with Git LFS: meshes (`.obj`, `.ply`, `.usd*`),
textures and images (`.png`, `.jpg`), videos (`.mp4`, `.gif`) and policy checkpoints (`.pt`). They were split out so
that `real2sim/` is small enough to copy into other repos (it holds only code, docs and configs, about 1 MB).

Paths here mirror `real2sim/`. For example, `objects/football/meshes/football_visual.obj` belongs at
`real2sim/objects/football/meshes/football_visual.obj`. To get a complete, working copy, merge the two folders:

```bash
git lfs install && git clone https://github.com/rkher2/real2sim.git && cd real2sim
rsync -a --exclude=README.md --exclude=.gitattributes real2sim_large_files/ real2sim/
```
