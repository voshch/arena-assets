# arena-assets

Build, query, and manage 3D model databases for [Arena](https://github.com/Arena-Rosnav).

`arena-assets` converts datasets of assets (objects, materials, humans, and sounds) into a searchable database: models are converted with Blender, optionally baked with Isaac Sim, and indexed in [ChromaDB](https://www.trychroma.com/) so they can be queried by natural-language description.

## Installation

```sh
pip install "./src[db]"
```

Python 3.12 or newer. The `db` extra (ChromaDB) is needed for `db build`, `db query` and `db list`, everything else runs without it.

Model conversion (building objects, human previews, importing object datasets) runs in Blender, which only ships for Python 3.11. It lives in its own package, [`blender/`](blender), and runs as a worker process:

```sh
uv tool install --python 3.11 ./blender
```

That puts `arena-assets-blender` on PATH. To use an existing environment instead, set `ARENA_ASSETS_BLENDER` to the worker command, for example `ARENA_ASSETS_BLENDER="/path/to/venv/bin/python -m arena_assets_blender"`.

The repository is also an `ament_python` ROS package: in the Arena workspace it is a member of the shared uv workspace and `colcon build` installs the `arena_assets` console script for `ros2 run arena_assets arena_assets`. The Blender worker is not part of that build.

## Usage

### Fetch prebuilt assets

```sh
# list available assets
arena-assets net default list

# walk a source by folders: object count and size below each folder, then the files
arena-assets net arena-public browse Common/Object

# list the folders of the files that match a path pattern, a star staying inside one folder
arena-assets net arena-public list --match '*/scenarios/*/version.json'

# give up after 10 s of silence or 60 s in total
arena-assets net --silence 10 --deadline 60 arena-public list

# download assets into a local directory
arena-assets net default fetch -o ./models Common/Material/Oak_Planks

# only download specific model formats, skip annotations
arena-assets net default fetch -o ./models --format usdz --no-annotation
```

Every source lives on the asset store at `ARENA_ASSETS_URL` (default `https://storage.arena-rosnav.org`) and is a bucket name: `arena-public` is the anonymous bucket with a flat layout (models at `<domain>/<Type>/<name>`, worlds at `<name>`, benchmark configs at `suites|contests|manifests/<name>`), `arena-internal` needs a token, and `default` stands for `arena-public`. The `public` bucket (folders `public/models`, `public/worlds`, `public/benchmarks`) is deprecated: it is still read with a one-time warning per source and every write to it is refused. Every kind takes its sources from `ARENA_BUCKETS` (comma list, default `arena-public`), preceded by the per-family entries `ASSET_BUCKETS`, `WORLD_BUCKETS` and `BENCHMARK_BUCKETS` with duplicates dropped, and `ARENA_BUCKETS=,` without family entries turns network sources off. A source downloads into `$ARENA_ASSETS_DIR/<source>/`, and a push goes to a kind's first source unless `--bucket` names another. A world cannot share a name with a model domain folder (Casper, Common, Hospital, Office, Residential, Warehouse) or a benchmark folder (suites, contests, manifests). Every store request, the gcloud token refresh and every upstream request of an importer send the User-Agent `arena_assets/<version>+g<commit>[.dirty] Python-urllib/<python>`, the commit read from the checkout's git or, in a fork without one, from the fork's `release.json`, and the version alone with neither. Listing and existence checks read the bucket's `index.json` (object names, sizes, sha256) once per `ARENA_ASSETS_TTL` seconds (default 86400) into `$ARENA_ASSETS_DIR/.index/` (`$ARENA_DATA_DIR/assets` when unset, an error with neither set), revalidate it by ETag after that, once more when a name is missing, whenever a fetch names a folder that is already there, such as an expired asset, and when a downloaded file is not the listed one or is gone, after which the fetch lists its paths again. An index entry with a `link` is an old name of another asset: `list` leaves it out, it exists and downloads like any other. An index whose `format` is newer than the client's (1, the default when it has none) fails with a request to update arena_assets. A read the store sends nothing on for 60 s fails. Downloads resume a partial `<file>.part` with a range request, are checked against the index sha256, wait for another download of the same file, and skip local files whose size and sha256 already match. A listed object the store answers with 404 is skipped with a warning, since the index can briefly list objects already gone. Every `net` verb reports a failure as one `error:` line on stderr and exits 1: no token (with how to get one), a refused token, a 403 naming the owner, a refused overwrite, an unreachable store. `arena test` and CI point `ARENA_ASSETS_URL` at a dead loopback port, so test suites never reach the store.

### Build a database

```sh
arena-assets db ./models build -i ./dataset
```

Build options are passed with `-o key=value`:

| option | asset types | effect |
| --- | --- | --- |
| `formats` | object | comma-separated model formats to export (`*` for all) |
| `previews` | object | render preview images |
| `max-texture` | object, material | fit every texture into this many pixels on its longer side and store 16-bit maps with 8 bits per channel (default `2048`, `0` keeps them as they are) |
| `obj-unit` | object | length of one unit of the `.obj` sources in meters, for example `0.01` for centimeters |
| `procthor` | object, material | export a ProcTHOR-compatible `asset-database.json` |
| `bake-mdl` | object | bake embedded MDL materials with Isaac Sim |
| `recompute-affordances` | object | recompute the z range of every affordance slot, hand-set ones included |

Each type is discovered under its own directory of the dataset (`Object`, `Material`, `Human`, `Sound`).

Sizes come from the unit the source file states (USD `metersPerUnit`, FBX unit scale, COLLADA `<unit>`, glTF meters). An `.obj` states none and is read in meters, with a warning over 5 m, unless `-o obj-unit` names the unit.

Vertex color channels no material reads are dropped on load, a uniform one is folded into its material, and at most one per mesh is left. A `.dae` holds one picture or one color per material and no glow picture, so the build warns with the object's name for everything it cannot hold and for every color, glow or picture that differs from the source (`arena_assets.utils.collada.collada_faults`). An object whose `.dae` Gazebo would draw broken is refused.

`--overwrite` controls re-building: `skip` (default) keeps existing entries, `overwrite` rebuilds them, `annotations` only refreshes annotations.

### Material looks

A material's `annotation.yaml` may carry the look that simulators without MDL give it: `texture` and `normal_texture`, pictures by their path inside the material, `color` as `"#RRGGBB"`, the surface color or with a `texture` the factor on the picture, and `texture_size`, the `[width, height]` in meters one picture covers. The build skips a material whose keys do not hold, with the reason in the log.

### Object lights

An object's `annotation.yaml` may carry `lights:`, one entry per light it emits: `name` (default `light`), `fixture` (`bulb`, `spot`, `downlight`, `panel` or `tube`), `pose` in the frame of the built model as `[[x, y, z], [w, x, y, z]]` or `[[x, y, z], [roll, pitch, yaw]]` (the light emits along the local -z axis of that pose, so `[1, 0, 0, 0]` shines straight down), `lumens`, `cct_K` (default 6500), for a spot `cone_deg`, and on an articulated object `link`. The build fills it from the lights of the source model (point lights become bulbs, spots keep their cone, area lights become panels or downlights, suns are skipped) unless the source annotation already lists lights, and strips the lights from every exported model, so the annotation is the only place an object's light lives. glTF sources carry point and spot lights, USD sources also carry area lights.

The stored lumens are what the runtime renders. A light from a non-USD source takes 683 lm per Blender watt and its color temperature from the light color. A Blender spot's power is that of a point light of the same on-axis intensity, so a spot keeps `683 * W * sin^2(cone/2) / 4`, the flux the runtime puts into its cone. A USD source's lights take their photometry from UsdLux, not from Blender's watts: `intensity * 2^exposure` (divided by the world-space surface area when `normalize` is set) over the world-space emitting area, sized by the prim's world scale, with `colorTemperature` when `enableColorTemperature` is set and a shaping cone below 90 degrees making a spot. The lumens invert the runtime's Isaac mapping (`intensity = 5 * lumens / (pi * fixture area)`, divided by `sin^2(cone/2)` for a spot): `pi * radiance * area / 5`, the area a spot's face area times `sin^2(cone/2)`, a sphere's area `4 * pi * r^2`. The runtime fixture then emits in Isaac the flux the source emits, so an asset authored for Isaac renders there as authored. The build matches each Blender light to its prim by name and ancestors, a light it cannot match keeps the Blender rule.

On an articulated object every extracted light gets `link`, the link of the articulation node it sits under by the rule that assigns meshes to links (the light's name or its nearest listed ancestor), the root link for the rest. The runtime moves a light with its link as the joints move.

A light may also carry `glow`, the name of the Blender material whose surfaces glow while the light is on. The build gives each extracted light the nearest emissive material: one whose Principled BSDF has a constant, non-black `Emission Color` and an `Emission Strength` above 0 (a textured emission never counts), measured from the light to the center of the bounding box of the faces using the material. Several lights may share one material, and an emissive material nearest to no light is left as it is. A hand-annotated `glow` must name a material used by the model, otherwise the build of that object fails with the list of its materials. Glow materials ship dark: their emission is cleared in every exported format, and the simulator lights them with the lamp. In the SDF export each glow material is a visual of its own, `glow_<material>` with the mesh `<name>.glow_<i>.dae` (`i` counts the glow materials in sorted name order), next to `visual` with the remaining faces in `<name>.dae`. A glow visual carries a `<material>` with the base color as `ambient` and `diffuse` and a black `specular` and `emissive`, unless the base color is textured.

### Object affordances

An object's `annotation.yaml` may carry `affordances:`, a map from an affordance kind to its slots. The kinds are `sit` and `place`, and an unknown kind fails the build of that object. A slot is a `bbox` over the seat surface in the frame of the built model, `[[x_min, x_max], [y_min, y_max]]`, and a `yaw`: the directions a person sitting there may face, an angle in radians, an axis (`+x`, `+y`, `-x`, `-y` or `xy`, as for `face`) or a list of them. A body rests anywhere inside the bbox and the legs hang over its edge, so each yaw points at an open edge of the seat. Slots of one object may overlap. Slots parse with `arena_simulation_setup.utils.affordance`, which the Arena workspace provides, so a standalone install reads and builds objects with affordances only next to it and lists such objects without their affordances.

```yaml
affordances:
  sit:
    - {bbox: [[-0.46, 0.48], [0.03, 0.72]], yaw: -y}
    - {bbox: [[-1.30, -0.56], [-1.13, -0.26]], yaw: [+x, -y]}
    - {}
```

The build adds a z range to each slot, from the floor of the object's bounding box up to the height of the seat surface seen from above inside the bbox: on a 2 cm grid of the model's top view, the 2 cm height bin between 0.2 and 0.9 m that covers the most cells, as the median of the cells within 5 cm of it. Without such a surface it takes `min(0.45, object height)` and warns. A slot whose source bbox already has a z range keeps it unless the build runs with `-o recompute-affordances`. A slot without a bbox, `{}` or `{yaw: ...}`, gets a square of up to 0.45 m clipped to the object, centered on the seat surface covering the most of the top view (the bbox center when there is none), facing its `yaw` or else `face`. At most one slot per kind may leave its bbox to the build. `--overwrite annotations` copies the z ranges of the last build, matching slots by their x and y ranges and the slot without a bbox to the one built slot no source bbox matches, when it faces the same way, and places the remaining slots (all of them with `-o recompute-affordances`) on the model the last build left in the database, so no model is exported again. Without that model, or when placing fails, the slots stay unplaced and the build warns.

`ObjectAnnotation.query_affordance(kind, slot)` returns a placed slot, one with a bbox and a yaw, as an `AffordanceSlot` and `affordance_slots()` returns every placed one. The slot schema (`Slot`, `structure_affordances`), the placed `AffordanceSlot` and the claims on them all live in `arena_simulation_setup.utils.affordance`, so the build and the runtime read slots the same way: an `AffordanceClaims`, one per placed object, keeps no two overlapping affordance boxes occupied at the same time, across all kinds. `available(kind)` lists the slots that overlap no occupied one, `closest(xy, kind)` returns the available slot nearest to an object-frame point (by distance to its box, 0 inside), and `claim` refuses a slot whose box overlaps an occupied one. Build it as `AffordanceClaims(annotation.affordance_slots())`, or as `AffordanceClaims.parse(affordances)` from the `affordances` block of a built `annotation.yaml`. A slot without a z range overlaps through all heights.

`arena-assets semantic seats` proposes sit slots with Gemini (install `arena_assets[vlm]` and set `GEMINI_API_KEY`):

```sh
arena-assets semantic seats propose ./dataset --renders ./models --out seats.yaml [--only Residential/Object/Sofa_B]...
arena-assets semantic seats apply seats.yaml ./dataset [--overwrite]
```

`propose` first asks which objects are for sitting, by asset path and description in batches of 50, unless `--only` names the assets. For each of them it sends the top-down and perspective previews of a build with `-o previews` and the worked example [seats_example.yaml](src/arena_assets/semantic/seats_example.yaml), asks `--samples` times (default 3) and keeps the slot count most answers agree on, the median box of matched slots and the facings most answers name. The example object is asked without its own example. It prints the tokens used and merges each object's proposal into `--out` as soon as it has it, keeping the objects already there. It stops at the first object whose samples all fail, the proposals so far kept. `apply` writes reviewed proposals into the source annotations, skipping objects that already have `sit` slots unless `--overwrite`, with which an empty list removes them. It checks every proposal before writing any file.

#### Place volumes

`affordances.place` lists volumes in which items rest, such as a table top, a shelf board or a drawer. Every volume is a prism over one footprint, written in one of three ways: a `bbox` `[[x_min, x_max], [y_min, y_max]]` or with a third `[floor, ceiling]` side, a `polygon` `[[x, y], ...]` with `z: [floor, ceiling]` and optional `holes` `[[[x, y], ...], ...]`, or a `circle` `{center: [x, y], r: radius}` with `z`, `null` as the ceiling leaving the volume open-top and a volume without heights unbuilt. A polygon may be concave but may not cross itself, holes are rings inside it that stay empty, and a circle reads as the 24-gon inscribed in it. Footprints are shapely polygons. Each entry takes an optional `yaw` (as for sit slots), a `link` and the build's `access` list of open sides (`-x`, `+x`, `-y`, `+y`). `link` names a link of `articulation.links` and is an error without one. The footprint stays in the model frame at joint value 0. A place footprint may not overlap the xy area of a sit slot. The object is tagged `hoi::place`.

```yaml
affordances:
  place:
  - {bbox: [[-0.5, 0.5], [-0.3, 0.3], [0.75, null]]}
  - {polygon: [[0.0, 0.0], [0.6, 0.0], [0.0, 0.6]], z: [0.75, null]}
  - {circle: {center: [1.2, 0.0], r: 0.4}, z: [0.7, null]}
  - {polygon: [[-0.5, 0.4], [0.5, 0.4], [0.5, 1.0], [-0.5, 1.0]], holes: [[[-0.1, 0.6], [0.1, 0.6], [0.1, 0.8], [-0.1, 0.8]]], z: [0.75, null]}
```

The build proposes volumes from the mesh with `place_volumes(points, triangles, area)` in `arena_assets.utils.affordance`, `area` a footprint or a polygon.

- **Supports:** On a 2 cm grid, cells whose highest horizontal triangle faces up (read with flipped normals when most cells vote that way) hold a support at least 3 cm above the object floor, or at least 1 cm above it when something lies above the support inside the object (an enclosed bottom shelf).
- **Free cells:** Every triangle, whatever its slope, blocks each cell its outline touches: a cell is free at a support level when nothing in it rises from within 1 cm of that level to above it, its floor is the highest part reaching up to the level and its ceiling the lowest part above, at least 5 cm higher.
- **Levels:** Supports are binned at 2 cm and the cells of one ceiling class (open top, or the same lowest surface above to 1 cm) give the levels.
- **Faces:** The face of a level is the union of the xy projections of its up-facing triangles, taken per 4 mm height slab, slivers under 1 mm2 dropped, vertices welded at 0.5 mm and large sets built from their boundary edges.
- **Gaps and holes:** Gaps of up to 4 cm between face parts (slatted and wire tops) are closed, concave corners of one part never. Holes in the face under 10 cm2 (scan noise) are filled, and triangles rising less than 1 cm above the floor do not cut it, the floor rising over them instead.
- **Cutting:** Every other triangle rising into the free height above the face is projected (a vertical one as a thin segment) and cut out with a 4 mm margin, the covered part of a face is the part under the lowest surface of its ceiling class, and each resulting polygon, simplified at 4 mm and inset 4 mm, is one volume, its holes kept (clutter baked into a top).
- **Shapes:** A polygon without holes that fits a circle within 2 cm becomes one circle volume, its radius the distance from the center to the face outline less 4 mm, and parts under 0.03 m2 or narrower than 10 cm are dropped.
- **Heights:** A volume's floor is the highest face triangle inside it and its ceiling the lowest surface above it, an open-top volume only where nothing lies above it. A closed volume survives only when at least one side face is less than half covered by mesh beyond it.
- **Check:** Every volume it returns passes the exact check `prism_violations(Triangles.of(points, triangles), volume)`, the number of triangles meeting the prism's interior shrunk by 1 mm, so an item lying fully inside a volume touches no mesh.
- **Repair:** A volume that triangles cross is repaired up to three times before it is dropped: a crossing part reaching at most 2 cm above the floor raises the floor to its top, any other lowers the ceiling to its bottom, keeping at least 5 cm of height.
- **Articulated objects:** On an articulated object the volumes of the model are found on its static mesh: the links of `links/` that no joint of role door, drawer, lid, cover, hatch, flap or window (or, without a role, no revolute or prismatic joint) moves, so compartments behind doors are found.
- **Bboxes in an annotation:** A two-side bbox expands into the volumes found inside its xy area, a three-side bbox is kept and the build warns when its floor is more than 2 cm from the nearest proposed floor, `-o recompute-affordances` expands every bbox again and `--overwrite annotations` carries the volumes of the last build.
- **Link volumes:** A `link` volume runs on that link's exported mesh (`links/<link>/<link>.obj`, stood up into the model frame) and an open-top proposal there closes at the highest link vertex within 5 cm of its footprint. Link volumes are placed after the links are exported, a refresh without the link bundles leaves them unplaced and warns.

`arena-assets semantic places` works like `semantic seats`, in two steps:

- **`propose`** asks Gemini which untagged objects of the kinds table, desk, counter, shelf, cabinet, cart or container (never chair, sofa, bench, stool or bed) can hold items and proposes the `hoi::place` tag. `--only` skips that name pass and needs no `GEMINI_API_KEY`. It then runs `place_volumes` on the built OBJ of each tagged object (`--renders`, a database root built with an obj model) and applies the rules below.
- **`apply`** writes the tag and the kept volumes into the source annotations. It leaves `sit` alone, ignores `dropped` and skips objects that already have `place` unless `--overwrite` is given.

An articulated object is read from the link meshes under `<renders>/<asset>/links/`: its static mesh, plus one pass per drawer link (the child of a prismatic joint of role drawer or none) whose volumes carry the `link`. Without those meshes the whole mesh is used, with a warning. A volume that crosses the whole mesh with every link closed, or with its drawer pulled out, is shrunk or dropped.

Fixed rules then drop these volumes, with no model involved:

- every volume of an object tagged `hoi::lie` (furniture to lie on) or of kind cookware or sanitary (hot or wet surface) or bag (soft goods)
- the open top of an object of kind equipment, appliance, dispenser or digital_system (a housing top, its closed shelves and drawer volumes stay)
- a closed volume narrower than 0.15 m (its footprint vanishes when inset by 7.5 cm) or under 0.15 m high
- an open top under 0.05 m2, or where a 15 cm item fits on less than half its area (beam tops of a heap, lumpy scans)
- a closed volume under 0.2 m high and less than 0.05 m above the object floor that is open on two opposite sides (fork pockets, gaps under a frame)

Everything else is kept, tall open roofs included. The proposals file holds `{tag, place, dropped}` per object, `dropped` listing each volume with its reason for the review.

### Object mass

An object's `annotation.yaml` may carry `mass:`, a positive number of kg. It marks the object as loose: every simulator spawns it as a free rigid body of that mass that gravity, contacts and grippers move, and the runtime gives it a TF frame for the whole episode. Objects without it stay where they are placed. On an articulated object it is the total: the root link weighs it less the links `articulation.masses` lists, in the URDF, the USD and the simulators, `masses` naming the root is refused, and so is a total not larger than the listed links' sum. An articulated object stays where it is placed. The build keeps it and the database carries it as the `mass` column.

### Object articulation

An object's `annotation.yaml` may carry `articulation:`, the links of its meshes, the joints between them and named joint states. `links` maps each link name to the source nodes whose meshes it takes, and a link may list no node (the intermediate link of a joint with two degrees of freedom). A joint has a `name`, a `type` (`revolute`, `prismatic`, `continuous` or `fixed`), a `parent` and a `child` link, an `origin` point and a unit `axis`, a `limit` `[lower, upper]` for revolute (radians) and prismatic (meters) joints, an optional `velocity` (rad/s or m/s), an optional `role` (`door`, `drawer`, `lid`, `cover`, `hatch`, `flap`, `window`, `hinge`, `handle`, `knob`, `button`, `switch`, `latch` or `lock`) and optional `dynamics`, the passive physics the source authors, each part optional: `friction` in N or N m, or `friction_coefficient`, PhysX's unitless joint friction that scales with the joint's load, `damping` in N s/m or N m s/rad, `armature` in kg or kg m^2 and a `spring` `{stiffness, rest}` in N/m or N m/rad pulling the joint toward `rest`, and an optional `latch` `{by, release}` holding the joint at its closed value while the limited joint `by` sits short of `release` (default 0.5), a fraction of its range, as a door bolt holds until its handle is pressed. `materials` maps a link to the surface its colliders have, `static_friction` and `dynamic_friction` coefficients and a `restitution` in [0, 1]. `masses` maps a link to its mass in kg, a link without an entry weighs 1 kg in the URDF and USD (the root, under an object `mass`, the rest of it, see [Object mass](#object-mass)) and its box at 150 kg/m3 (0.2 to 20 kg) in the simulators, and the build and the simulators keep the masses as authored at any scale. `states` maps a state name to the values of some joints. The links form one tree under the root link, the one no joint has as its child. `detents` names positions of single joints, `<joint>: {<name>: <value>}` with each value inside the joint's limit, such as the clicks of a dial, read and written at runtime as the joint's `setting.` field, and the build scales prismatic ones with the model like the states. State, joint and detent names avoid the runtime's field names `state`, `target`, `moving`, `blocked`, `openness`, `pos`, `angle`, `setting` and `q`.

```yaml
articulation:
  links:
    cabinet: [body]
    door: [door]
    drawer: [drawer_front, drawer_box]
  joints:
    - {name: hinge, type: revolute, parent: cabinet, child: door, origin: [0.45, -0.3, 0.0], axis: [0, 0, 1], limit: [0.0, 1.6]}
    - {name: slide, type: prismatic, parent: cabinet, child: drawer, axis: [0, -1, 0], limit: [0.0, 0.35], velocity: 0.2, role: drawer, dynamics: {friction: 4.0, damping: 10.0}}
  materials:
    drawer: {static_friction: 0.5, dynamic_friction: 0.3}
  masses:
    door: 4.0
    drawer: 2.5
  states:
    closed: {hinge: 0.0, slide: 0.0}
    open: {hinge: 1.6, slide: 0.35}
  detents:
    hinge: {ajar: 0.4}
```

The modeled mesh is the object at all joint values 0, where every link frame coincides with the model frame. In a build dataset, `origin` and `axis` are in the frame of the source model in meters, Z up, as for `collider:`, and the build moves them with the model when it stands the model upright on the floor, so the built annotation holds them in the frame of the built model. The articulation parses with `arena_simulation_setup.utils.articulation`, which the Arena workspace provides, and an articulation that does not parse keeps the object out of the build with the reason.

A mesh object of the model belongs to the link whose nodes name it or its nearest listed ancestor, both compared without Blender's duplicate suffix such as `.001`, and the root link takes every mesh no link claims. A USD source of an articulated object loads with every Xform kept as an object of its own, so an Xform holding a single mesh is a node under its own name. A listed node that matches no object fails the build of that object with the missing nodes and the objects the model has.

Next to the whole models at rest, which stay as without an articulation, the build writes:

- `links/<link>/` for every link with meshes: a static object bundle in the build's formats plus `obj` (`<link>.usdz`, `<link>.sdf/<link>.sdf`, `<link>.obj/<link>.obj`, ...), its geometry in the frame of the built model, and an `annotation.yaml` with the link's `name`, `path` and `bounding_box`. Its USD meshes get the static triangle-mesh collision the object's have, and an object `collider:` is not baked into links.
- `<name>.urdf`: one URDF link per articulation link, each link frame at its parent joint, visual and collision meshes `links/<link>/<link>.obj/<link>.obj` offset back into the model frame, an inertia of the link's box at its `masses` entry or 1 kg, a `<limit>` with the joint's velocity on revolute and prismatic joints, and a `<dynamics>` with the authored `damping` and `friction`.
- `<name>.articulated.usda`: a Z-up meters stage whose default prim `/<name>` is the articulation root, one rigid body Xform per link of its `masses` entry or 1 kg referencing the link's USD model (links without meshes are empty Xforms), a fixed joint from the world to the root link, and per joint a `PhysicsRevoluteJoint` (also for continuous joints, without limits), `PhysicsPrismaticJoint` or `PhysicsFixedJoint` between the parent and child link with the joint axis as its X axis, limits in degrees or meters, the authored dynamics as `physxJoint:jointFriction` and `armature`, an axis friction effort and a force drive carrying the damping and the spring (gains and rest per degree on angular joints), and each link with a material bound to a `physics_material` of its own for physics. The build writes it when it exports a USD format.
- `swept` in the built `articulation:`, the box `[[x_min, x_max], [y_min, y_max], [z_min, z_max]]` the links cover over every reachable joint value. `bounding_box` stays the box at rest.

The database stores `articulated` for every object and the articulation as JSON for an articulated one. The runtime fills what a joint does not author from its role and kind, see the [sim README](../arena_runtime/arena_runtime/arena_runtime/sim/README.md). `--overwrite annotations` keeps the articulation of the last build, since a changed articulation changes the exported links, and warns that a source articulation the last build lacks needs a model build.

### Sound assets

A sound asset is a directory `Sound/<Name>/` holding its wav files and a `<Name>.yaml` manifest (version 2: `kind`, `level_db`, `loop`, `variants`, optional `desc` and `tags`). The manifest is the only annotation source: the build derives `annotation.yaml` from it (tags are the manifest tags, every variant's tags, and `kind::<kind>`, stamped with the ASA revision) and fails on a manifest with the wrong version or without `kind`, `level_db` or `variants`.

```sh
arena-assets db ./sounds build -t sound -i ./dataset
arena-assets db ./sounds query sound "robot motor hum" --filter "level_db>50"
arena-assets db ./sounds query sound "steps on wood" --filter "kind=footstep" -n 3
```

`kind`, `loop`, `level_db`, and the comma-joined variant ids are stored as metadata.

### Import upstream datasets

```sh
arena-assets import                         # registered sources by kind, with license verdict and host
arena-assets import object                  # sources of one kind
arena-assets import object gso              # item ids of one source
arena-assets import object gso Cole_Hardware_Hammer_Black -o ./gso
```

Each import converts items of an upstream dataset (objects, materials, worlds, scenarios, benchmark suites, sounds, recorded episodes) into local items under the imported root, marked with an `ATTRIBUTION.yaml`. [IMPORTING.md](IMPORTING.md) documents the pipeline and every source.

### Private buckets

Reads are anonymous until the store refuses them with a 401 or 403, then they retry with a bearer token from the `ARENA_ASSETS_TOKEN` environment variable, `gcloud auth print-access-token`, or, without a working gcloud CLI, a token refreshed from the active account's login in the gcloud config directory (`$CLOUDSDK_CONFIG`, default `~/.config/gcloud`), in that order. The store accepts tokens of the gcloud CLI client only. `GET <ARENA_ASSETS_URL>/_api/whoami` with the token shows what it may read and write. The `arena-public` bucket never needs a token, and private access is `ARENA_BUCKETS=arena-public,arena-internal` in `$ARENA_WS_DIR/.env`.

### Upload a built database

```sh
arena-assets net arena-public author ./models -d Common
```

Files whose sha256 the index already lists under the same name are skipped, everything else is sent with `PUT` and its `X-Content-SHA256`. The last stdout line is a JSON summary, `{"files", "sent", "skipped", "bytes"}`. Existing objects with other content are replaced, `--no-overwrite` makes the store refuse them instead. The store takes files up to 4 GiB and the upload checks every file before it sends the first. Uploading requires write access: a token is taken from `--token`, then as for reads. A refusal prints the store's reason, which names the object's owner.

### Delete objects

```sh
arena-assets net arena-internal delete recordings/take.mp4
arena-assets net arena-internal delete -r worlds_draft/office
```

`-r` deletes every object below each named folder, a whole source is never selected. Each deleted name is printed. Only the object's uploader or an admin may delete it, with the same token resolution as uploads.

### Query

```sh
# best match (prints the asset path)
arena-assets db ./models query material "light brown wood"

# top 5 matches with distance scores
arena-assets db ./models query object "office chair" -n 5 --scores

# constrain by size (width/depth/height/volume in meters, repeatable)
arena-assets db ./models query object "office chair" --filter "height<1.0" --filter "volume>0.05"

# list everything of a type
arena-assets db ./models list material
```

All logs and progress bars go to stderr; stdout only carries the results, so output can be piped.

### Splat walls and objects

`arena-assets splat` turns a trained 3D Gaussian splat of a real wall into an object bundle that a wall kind places with its `model:` directive. With `--object` it frames a free-standing object instead, see [Splat objects](#splat-objects). The recipe for a wall, from capture to a pushed bundle:

1. Capture a phone video or photos of the wall area and run COLMAP on them (3DGRUT reads COLMAP layouts).
2. Train with 3DGRUT and export OpenUSD:

   ```sh
   python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=<scene> out_dir=<out> experiment_name=<name> \
       dataset.downsample_factor=2 strategy.add.max_n_gaussians=4000000 \
       export_usd.enabled=true export_usd.export_cameras=false export_usd.export_background=false
   ```

   4M Gaussians at downsample factor 2 gave the best look, about 20 min on an RTX PRO 6000. Export without cameras and background, because Isaac's SpawnPrims turns the default light off for assets that carry lights.
3. Register and crop the export into a bundle directory that the object resolver finds, for example a world's `assets/Common/Object/<name>`:

   ```sh
   arena-assets splat <out>/<name>/<run>/export_last_lightfield.usdz ./assets/Common/Object/<name> --points <name>.txt --width 3.2 --height 2.5
   ```

   Registration, crop and `--drop` boxes are given in the wall frame: meters, origin at the base midpoint of the captured wall, X along the wall, Y facing into the room and Z up, with Y = 0 on the captured wall plane. `--points FILE` fits the registration (uniform scale, rotation, translation) from at least 3 non-collinear correspondences, one `sx sy sz tx ty tz` per line (a point in the source stage and the same point in the wall frame), and prints the fitted scale and the RMS residual in meters. `--matrix` takes a known transform instead: 16 numbers in one quoted argument, row-major, `p_target = M @ p_stage`.

   The crop keeps X within `--width`, Z from `--floor` (default 0.03) to `--height`, and Y from `-behind` (default 0) to `--depth` (default 0.05). Captured geometry is seen by Isaac lidar and depth cameras but has no collision, so the default keeps only 5 cm in front of the wall plane and deeper crops are opt-in. `--drop 'XMIN YMIN ZMIN XMAX YMAX ZMAX'` (repeatable) removes the Gaussians inside a wall-frame box. `--max-scale` (default 0.2 m) removes oversized Gaussians, which would blow up the extent.

   The bundle origin is the wall base midpoint at the back of the crop: the bundle is the wall frame shifted by `+behind` along Y, and the physical wall of the wall kind sits at its Y = 0, so the whole capture lies in front of that wall. With the default `--behind 0` nothing behind the captured wall plane is kept. With `--behind B` the captured wall surface stands B meters in front of the physical wall, seen by lidar and depth cameras but not solid.

   The bundle holds `<name>.gaussians.usdc` (the kept Gaussians), `<name>.usda` (a Z-up wrapper in meters that carries the registration), `annotation.yaml` and, with `--collider-mesh`, the collider (see [Splat colliders](#splat-colliders)).
4. The rule: anything standing out from the wall must be wholly inside or wholly outside the crop, otherwise its cut parts float. A floor plant whose leaves reached into the crop had to be taken out with `--drop`.
5. Publish with `arena asset push object <name>`.
6. Place it in a wall kind:

   ```yaml
   main:
     - material: Plaster_Wall      # the wall: collision, lidar, map, and the backdrop behind the capture
       height: 2.6
       shadows: false
     - model: <name>
       at: 50%
   ```

   - The segment is an ordinary drawn wall on the wall line.
   - It shows through holes in the capture.
   - `shadows: false` keeps simulator shadows off the capture, whose lighting is baked in.

   Isaac only: Gazebo and the other simulators skip the USD-only object and draw the wall.

#### Splat objects

`--object` frames a free-standing object, captured from all sides, as a bundle that worlds and scenarios place like any other static object. Capture and training follow steps 1 and 2 above, then:

```sh
arena-assets splat <export>.usdz ./assets/Common/Object/<name> --object --matrix '<16 numbers>' --width 1.2 --depth 1.2 --height 1.1
```

- Registration, crop and `--drop` boxes are given in the object frame: meters, origin on the floor under the object center, X and Y level with Y toward the object front, Z up. `--points` and `--matrix` work as for walls.
- The crop keeps X within `--width`, Y within `--depth` (required), both centered on the origin, and Z from `--floor` (default 0.03, which cuts the captured floor away) to `--height`. `--behind` applies to walls only.
- The bundle origin is the object frame origin, so a pose at floor height stands the object on the floor, and `annotation.yaml` records the crop as the bounding box.

Place it like any other object, in a world level's or a scenario's `objects:` list:

```yaml
objects:
  - {name: garden_table, model: <name>, pose: [5.0, 4.0, 0.0]}
```

Without a collider the object is visual only. Isaac cameras, lidar and depth cameras see it, physics does not: robots drive through it. The task generator keeps spawns and goals off its bounding box, and humansim receives the box as an obstacle. The capture's lighting is baked in. Isaac only: Gazebo and the other simulators skip it.

#### Splat colliders

`--collider-mesh FILE` gives a splat bundle a collider at build time. FILE is a triangle mesh of the same capture, `.obj` or `.ply`, in the source stage frame of the export, for example a surface reconstructed from the training views. Building that mesh is outside this tool. It is registered with the same `--matrix` or `--points` as the Gaussians and cropped by the same box: a triangle stays only with all its corners inside the crop and none inside a `--drop` box, and the verb prints how many it keeps. The kept triangles are baked into `<name>.usda` as described under [Colliders](#colliders). The bundle has no SDF of its own, so the verb also writes `<name>.sdf/<name>.sdf` holding only the collision: Gazebo then has the obstacle without the capture.

### Colliders

An object's `annotation.yaml` may name a collider mesh under `collider:`. It replaces the object's collision in every model the bundle holds, while cameras, lidar and depth cameras keep seeing the visual model:

- USD (`<name>.usdz`, `.usd`, `.usda` or `.usdc`): an invisible static triangle-mesh collider `collider/mesh` under the default prim, with the collision of the visual meshes switched off (`physics:collisionEnabled = false`). Without one, the build gives every visual mesh a static triangle-mesh collision, as the SDF has.
- SDF (`<name>.sdf/<name>.sdf`): the only `<collision>`, named `collider`, with the mesh `<name>.collider.obj` next to the SDF. An SDF without one collides with its visual meshes.
- The mesh itself stays in the bundle as `<name>.collider.obj`, which the built annotation names.

In a build dataset, `collider:` names an `.obj` or `.ply` triangle mesh in the object's source directory, in the frame of the source model in meters, Z up. The build moves the mesh with the model when it stands the model upright on the floor, then bakes it into every exported format.

`arena-assets collider BUNDLE MESH` does the same for a built bundle directory, for example a pulled object or a world-local copy:

```sh
arena-assets collider ./assets/Common/Object/<name> <hull>.obj
arena-assets collider ./assets/Common/Object/<name> --remove
```

- MESH is an `.obj` or `.ply` triangle mesh (ASCII or binary, polygons are split into triangles) in the bundle frame, the frame of the bundle's models in meters, Z up. `--matrix` maps a mesh from another frame into it.
- It bakes into the models present in the directory and prints them. A bundle pulled with only some formats gets the collider only in those.
- Running it again replaces the collider. `--remove` takes it out of the models, which then collide as they were built, and deletes `<name>.collider.obj` and the annotation entry.
- `arena asset push object <name>` publishes the changed models with the bundle.

### Collision pieces

MuJoCo collides a mesh as convex pieces. `arena launch` cuts the missing ones before it starts and keeps them in `$ARENA_DATA_DIR/cache/hulls`. A mesh is read again only when its size or dates changed, `$ARENA_DATA_DIR/cache/digests.tsv` keeps the digests. A COLLADA mesh is cut in meters, scaled by the `<unit>` it declares. The cut aims at an error of 2 % of the mesh's longest side, between 3 and 30 mm, with at most 512 pieces per file.

- `arena preload <world>` cuts a world ahead of time, `arena-assets pieces PATH` a folder of assets.
- `arena asset import`, `arena asset push` and `arena-assets db build` write `<mesh file>.hulls.obj` beside the mesh, which ships the pieces with the model. `--no-pieces` skips that on import.
- `collision: simple` in an object's `annotation.yaml` keeps one hull per connected part.
- A mesh whose cut fails collides as one hull. The log names it, and the next start tries again.

## If your materials are missing in the output model

USD files can contain embedded MDL materials, which need to be baked before Blender can bake them correctly.
You can specify `-o bake-mdl=/path/to/isaacsim/python.sh` to enable automatic baking of MDL materials during database build.
Specifying `-o bake-mdl` without a path uses a docker image from the [Nvidia nvcr registry](https://nvcr.io/nvidia/isaac-sim). (May not work consistently.)

## Development

```sh
pip install "./src[db,test]"
pre-commit install

pytest tests/
ruff check . && ruff format src
```

`pytest tests/` leaves out the tests marked `network`, which reach the upstream hosts of the
importers. `pytest -m network tests/` runs them.
