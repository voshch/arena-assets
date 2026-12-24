"""Pieces command: cut the collision pieces of the models in asset folders."""

from pathlib import Path

import typer

from .utils import safe_echo

HELP = """Cut the convex pieces MuJoCo collides with, and write them beside the meshes.

PATH is a folder of assets: one object bundle, a world with its own assets, or a whole database. Every mesh a model below it collides with gets a FILE.hulls.obj, one OBJ object per convex piece. A model that carries them starts without cutting. Pieces that still fit their mesh stay as they are. 'collision: simple' in an object's annotation.yaml asks for one hull per connected part instead of the exact shape.

'arena asset import' does this for what it imports and 'arena asset push' for what it publishes, so this is for folders filled by hand or by 'arena-assets db build'."""

EPILOG = """Example: arena-assets pieces ./Object/SM_Chair_01a"""


def pieces_command(
    ctx: typer.Context,
    paths: list[Path] = typer.Argument(..., metavar="PATH...", help="Folder holding object bundles, at any depth"),
):
    """Cut the collision pieces of every model below each PATH."""
    from arena_assets.hulls import ship

    if absent := [str(path) for path in paths if not path.is_dir()]:
        typer.echo(f"arena-assets pieces: {', '.join(absent)} is not a directory, nothing was cut", err=True)
        raise typer.Exit(1)
    written = ship(paths, lambda line: safe_echo(line, ctx))
    for path in written:
        print(path)
    safe_echo(f"wrote {len(written)} file(s), {sum(path.stat().st_size for path in written) / 1e6:.1f} MB", ctx)


def add_to_cmd(cmd: typer.Typer):
    cmd.command("pieces", help=HELP, epilog=EPILOG, no_args_is_help=True)(pieces_command)
