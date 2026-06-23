import os

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import argparse
import sys
from pathlib import Path

from src.config.loader import load_config
from src.trainer.engine import train
from src.utils.checkpoint import get_ckpt_dir
from src.utils.logger import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Quantum Medical Image Segmentation")
    parser.add_argument(
        "-c", "--config", type=str, required=True, help="Name of the config file"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Force fresh training by wiping checkpoints",
    )

    args = parser.parse_args()

    logger = setup_logger()
    logger.info("[bold cyan]🚀 Starting Quantum Medical Segmentation Pipeline...[/]")

    try:
        config_path = Path(args.config)
        if config_path.parent == Path("."):
            config_path = Path("configs") / config_path

        logger.info(f"Loading configuration from: [yellow]{config_path}[/]")

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")

        cfg = load_config(str(config_path))

        if args.reset:
            ckpt_dir = get_ckpt_dir(cfg)
            if ckpt_dir.exists():
                logger.info(
                    f"[bold red]⚠️  --reset flag detected! Wiping existing files in {ckpt_dir.name}/[/]"
                )
                for item in ckpt_dir.iterdir():
                    if item.is_file():
                        item.unlink()

        # Start the engine cleanly
        train(cfg)

    except FileNotFoundError as e:
        logger.error(f"[bold red]{e}[/]")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning(
            "\n[bold red]⚠️ Training interrupted by user (Ctrl+C). Exiting gracefully.[/]"
        )
        sys.exit(0)
    except Exception:
        logger.exception("[bold red]❌ A fatal error occurred during execution![/]")
        sys.exit(1)


if __name__ == "__main__":
    main()
