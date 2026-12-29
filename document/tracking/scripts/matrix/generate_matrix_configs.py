"""
Generate the 28 tracking configs of the detector x Re-ID comparison matrix.

Each config is a copy of its base config (config/tracking/bytetrack.yaml or botsort_reid_timm.yaml) that differs only in
the detection source (cache), the detector weights, the output directory and, for BoTSORT, the per-class Re-ID writing.
The generated files go to runs/tracking/model_matrix/<run_id>/configs/ and an existing run is never overwritten.
"""

import argparse
from datetime import datetime
from pathlib import Path

from safetrajai.matrix.configs import MODEL_MATRIX_ROOT, MatrixConfigError, generate_matrix_configs, list_combos
from safetrajai.matrix.definition import MatrixDefinitionError, load_matrix_definition
from safetrajai.paths import PROJECT_ROOT

DEFAULT_MATRIX = PROJECT_ROOT / "config" / "tracking" / "matrix" / "detector_reid_matrix.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", default=f"matrix_{datetime.now():%Y%m%d_%H%M%S}", help="run directory name (default: matrix_<timestamp>)")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX, help="matrix definition YAML")
    parser.add_argument("--output-root", type=Path, default=MODEL_MATRIX_ROOT, help="parent of the run directory")
    parser.add_argument("--dry-run", action="store_true", help="list the combos and exit without writing files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        definition = load_matrix_definition(args.matrix)
    except MatrixDefinitionError as error:
        raise SystemExit(str(error))

    combos = list_combos(definition)
    print(f"run id : {args.run_id}")
    print(f"combos : {len(combos)}")
    for combo in combos:
        print(f"  {combo.combo_id}")
    if args.dry_run:
        return

    try:
        written = generate_matrix_configs(definition, args.run_id, model_matrix_root=args.output_root)
    except MatrixConfigError as error:
        raise SystemExit(str(error))
    print(f"wrote {len(written)} configs to {args.output_root / args.run_id / 'configs'}")


if __name__ == "__main__":
    main()
