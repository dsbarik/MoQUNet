import logging

from rich.logging import RichHandler


def setup_logger():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.hasHandlers():
        logger.handlers.clear()

    console_handler = RichHandler(
        rich_tracebacks=True,
        markup=True,
        show_path=False,
        show_time=False,
        show_level=True,
    )

    logger.addHandler(console_handler)
    return logger


def log_config(cfg):
    """Dynamically logs the Pydantic config line-by-line using Rich markup."""
    logger = logging.getLogger(__name__)
    data = cfg.model_dump()

    # 1. Gather all rows and format data
    sections = []
    for section, values in data.items():
        sec_rows = []
        if isinstance(values, dict):
            first = True
            for k, v in values.items():
                val_str = f"{v:.3g}" if isinstance(v, float) else str(v)
                sec_str = section if first else ""
                sec_rows.append((sec_str, str(k), val_str))
                first = False
        else:
            sec_rows.append((str(section), "", str(values)))
        sections.append(sec_rows)

    # 2. Calculate dynamic column widths
    c1 = max(
        len("Section"), max((len(r[0]) for sec in sections for r in sec), default=0)
    )
    c2 = max(len("Key"), max((len(r[1]) for sec in sections for r in sec), default=0))
    c3 = max(len("Value"), max((len(r[2]) for sec in sections for r in sec), default=0))

    # 3. Draw the table line-by-line (Emulating box.SQUARE_DOUBLE_HEAD)
    logger.info(
        "[bold cyan]┌"
        + "─" * (c1 + 2)
        + "┬"
        + "─" * (c2 + 2)
        + "┬"
        + "─" * (c3 + 2)
        + "┐[/]"
    )
    logger.info(
        f"[bold cyan]│[/] [bold green]{'Section':<{c1}}[/] [bold cyan]│[/] [bold cyan]{'Key':<{c2}}[/] [bold cyan]│[/] [bold magenta]{'Value':<{c3}}[/] [bold cyan]│[/]"
    )
    logger.info(
        "[bold cyan]╞"
        + "═" * (c1 + 2)
        + "╪"
        + "═" * (c2 + 2)
        + "╪"
        + "═" * (c3 + 2)
        + "╡[/]"
    )

    for i, sec_rows in enumerate(sections):
        for sec, key, val in sec_rows:
            logger.info(
                f"[bold cyan]│[/] [bold green]{sec:<{c1}}[/] [bold cyan]│[/] [cyan]{key:<{c2}}[/] [bold cyan]│[/] [magenta]{val:<{c3}}[/] [bold cyan]│[/]"
            )

        # Add a row separator after every section except the last
        if i < len(sections) - 1:
            logger.info(
                "[bold cyan]├"
                + "─" * (c1 + 2)
                + "┼"
                + "─" * (c2 + 2)
                + "┼"
                + "─" * (c3 + 2)
                + "┤[/]"
            )

    logger.info(
        "[bold cyan]└"
        + "─" * (c1 + 2)
        + "┴"
        + "─" * (c2 + 2)
        + "┴"
        + "─" * (c3 + 2)
        + "┘[/]"
    )
