import argparse
import sys
from pathlib import Path

from stream_processor.orchestrator import LPRPipeline
from stream_processor.utils.config import load_config
from stream_processor.utils.logger import log, setup_logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    ap.add_argument("--no-display", action="store_true", help="Disable live UI")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(verbose=args.verbose)

    try:
        config = load_config(args.config)
        # Attach the config path so orchestrator can save updates
        root_dir = Path(__file__).resolve().parents[2]
        config["_config_path"] = str(root_dir / args.config)
    except Exception as e:
        log.error(f"Failed to load config: {e}")
        return 1

    if args.no_display:
        config["runtime"]["display"] = False

    try:
        pipeline = LPRPipeline(config)
        pipeline.run()
    except Exception as e:
        log.error(f"Pipeline error: {e}")
        import traceback

        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
