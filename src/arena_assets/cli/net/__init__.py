"""Network command group for arena_assets CLI."""

import os
import signal

import typer

from .author import add_to_cmd as add_author_cmd
from .browse import add_to_cmd as add_browse_cmd
from .delete import add_to_cmd as add_delete_cmd
from .exists import add_to_cmd as add_exists_cmd
from .fetch import add_to_cmd as add_fetch_cmd
from .list import add_to_cmd as add_list_cmd


def _stop_after(seconds: float) -> None:
    """Exit 1 with one error line when the process still runs after `seconds`, hanging transfers included."""

    def _expired(signum: int, frame: object) -> None:
        del signum, frame
        os.write(2, f"error: the asset store took longer than {seconds:g} s\n".encode())
        os._exit(1)

    signal.signal(signal.SIGALRM, _expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def add_to_cmd(cmd: typer.Typer):
    """Add network command group to the main CLI."""

    net_app = typer.Typer(
        name="net",
        help="Network operations for arena assets",
        rich_markup_mode="rich",
        no_args_is_help=True,
    )

    @net_app.callback()
    def net_callback(
        ctx: typer.Context,
        source: str = typer.Argument(help="Asset store source, <bucket>\\[/<folder>] such as arena-public or arena-internal, `default` for arena-public"),
        silence: float | None = typer.Option(None, "--silence", min=0.1, help="Give up when the store sends nothing for this many seconds instead of 60"),
        deadline: float | None = typer.Option(None, "--deadline", min=0.1, help="Give up when the whole command takes longer than this many seconds"),
    ):
        """Network operations with specified source."""
        if deadline is not None:
            _stop_after(deadline)
        if silence is not None:
            from arena_assets.impl import fetch

            fetch.READ_TIMEOUT_S = silence
        if ctx:
            ctx.ensure_object(dict)
            if source == "default":
                from arena_assets.impl.fetch import DEFAULT_SOURCE

                source = DEFAULT_SOURCE
            ctx.obj["source"] = source
            if ctx.parent and ctx.parent.obj:
                ctx.obj["silent"] = ctx.parent.obj.get("silent", False)

    add_fetch_cmd(net_app)
    add_exists_cmd(net_app)
    add_list_cmd(net_app)
    add_browse_cmd(net_app)
    add_author_cmd(net_app)
    add_delete_cmd(net_app)

    cmd.add_typer(net_app, name="net")
