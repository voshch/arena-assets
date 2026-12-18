"""Place volume proposals from the mesh, filtered by rules, and their merge into source annotations."""

from pathlib import Path

import typer
import yaml

from arena_assets.semantic import places, seats

from ..utils import safe_echo
from .common import Thinking, fail, name_pass, read_proposals, usage

GROUP = "places"


def propose_command(
    ctx: typer.Context,
    source: Path = typer.Argument(..., help="Source dataset root holding <Domain>/Object/<Name>/annotation.yaml", exists=True, file_okay=False),
    renders: Path = typer.Option(..., "--renders", "-r", help="Built database root holding <asset>/annotation.yaml and the built <name>.obj of each asset", exists=True, file_okay=False),
    out: Path = typer.Option(..., "--out", help="YAML file mapping asset paths to {tag, place, dropped}, 'apply' reads tag and place. Rewritten after every asset, an existing file is merged into: its other assets are kept, re-proposed ones replaced", dir_okay=False),
    only: list[str] = typer.Option([], "--only", help="Asset path such as Office/Object/Desk_A to propose for, skipping the name pass and the hoi::place tag check, so no GEMINI_API_KEY is needed. Repeat for several"),
    model: str = typer.Option("gemini-3.8-flash", "--model", help="Gemini model id"),
    thinking: Thinking = typer.Option(Thinking.LOW, "--thinking", help="Gemini thinking level, as the model supports"),
):
    """Propose the hoi::place tag for table-like objects (Gemini name pass, skipped with --only), then the mesh-found volumes of each tagged object that the kind and shape rules keep, writing proposals with the dropped volumes and their reasons for review. The name pass needs GEMINI_API_KEY and arena_assets[vlm]."""
    files = seats.object_annotations(source)
    if unknown := [asset for asset in only if asset not in files]:
        raise fail(GROUP, f"no source annotation for {', '.join(unknown)} under {source}, asset paths look like {next(iter(files), 'Office/Object/Desk_A')}")
    proposals = read_proposals(GROUP, out, "place volumes")
    tagged, candidates = places.classify(files)
    gemini = None
    if only:
        reviewed = list(only)
    else:
        try:
            gemini = seats.Gemini(model, thinking.value)
        except RuntimeError as e:
            raise fail(GROUP, str(e)) from None
        newly = name_pass(gemini, GROUP, places.NAMES_PROMPT, places.NAMES_SCHEMA, places.parse_placeable, candidates, files, "pass --only")
        reviewed = sorted({*tagged, *newly})
        safe_echo(f"name pass: {len(newly)} of {len(candidates)} untagged candidates can hold items, {len(tagged)} objects are tagged already", ctx)

    proposed: list[str] = []
    missing: list[str] = []
    for asset in reviewed:
        built = places.built_mesh(renders, asset)
        if built is None:
            missing.append(asset)
            continue
        points, triangles, bbox = built
        articulated, split = places.link_split(renders, asset)
        if articulated and split is None:
            safe_echo(f"{asset}: no link meshes under {renders / asset / 'links'}, proposing on the whole mesh with the doors shut", ctx)
        found = places.mesh_proposals(points, triangles, bbox, split)
        kept, dropped = places.sort_volumes(found, places.kinds_of(files[asset]), bbox.min_z, places.uses_of(files[asset]))
        proposals[asset] = {"tag": asset not in tagged and bool(kept), "place": [volume.unstructure() for volume in kept], "dropped": dropped}
        seats.write_atomic(out, seats.dump_yaml(proposals))
        proposed.append(asset)
        safe_echo(f"{asset}: {len(kept)} of {len(found)} volumes kept" + "".join(f"\n  dropped {places.describe(entry)}: {entry['reason']}" for entry in dropped), ctx)

    if gemini is not None:
        safe_echo(usage(gemini), ctx)
    if missing:
        safe_echo(f"{len(missing)} assets have no built obj under {renders}, build them with an obj model: {', '.join(missing)}", ctx)
    safe_echo(f"wrote {len(proposed)} proposals to {out}, review them, then run: arena-assets semantic places apply {out} {source}", ctx)


def apply_command(
    ctx: typer.Context,
    proposals: Path = typer.Argument(..., help="Proposals YAML written by 'propose'", exists=True, dir_okay=False),
    source: Path = typer.Argument(..., help="Source dataset root the proposals were made for", exists=True, file_okay=False),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace place volumes an annotation already has, otherwise it is skipped"),
):
    """Write reviewed place volumes and the hoi::place tag into the source annotation.yaml files, leaving sit slots alone."""
    data = yaml.safe_load(proposals.read_text()) or {}
    if not isinstance(data, dict):
        raise fail(GROUP, f"{proposals} must map asset paths to {{tag, place}}, as 'propose' writes it")
    try:
        written, skipped = places.apply_places(data, source, overwrite=overwrite)
    except ValueError as e:
        raise fail(GROUP, f"{e}. Nothing was written, fix {proposals} and rerun") from None
    safe_echo(f"wrote place volumes into {len(written)} annotations, skipped {len(skipped)}" + (f" (existing volumes kept, pass --overwrite to replace them, or no source annotation): {', '.join(skipped)}" if skipped else ""), ctx)


def add_to_cmd(semantic_cmd: typer.Typer):
    places_app = typer.Typer(
        name="places",
        help="Place volumes of objects: 'propose' tags table-like objects and keeps the mesh volumes the kind and shape rules allow, writing a review file, 'apply' merges it into the source annotations.",
        no_args_is_help=True,
    )
    places_app.command("propose", no_args_is_help=True)(propose_command)
    places_app.command("apply", no_args_is_help=True)(apply_command)
    semantic_cmd.add_typer(places_app, name="places")
