import argparse
import logging
import sys
from pathlib import Path

from pytz import country_names

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DISALLOWED_SUBSTRINGS = [
    "jesu", "kulunkulu", "ehova", "modimo", "yesu", "mwari", "beibele", "bhayibheli"
]

def filter_file(input_path: Path, output_path: Path) -> None:
    """
    Filters out lines from the input file that contain disallowed substrings.
    
    Args:
        input_path (Path): Path to the input text file.
        output_path (Path): Path where the filtered output should be saved.
    """
    if not input_path.exists():
        logger.error(f"Input file does not exist: {input_path}")
        sys.exit(1)

    # Prepare list of disallowed substrings including country names
    disallowed = list(DISALLOWED_SUBSTRINGS)
    disallowed.extend([name.lower() for name in country_names.values()])

    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting to filter: {input_path}")
        lines_kept = 0
        lines_removed = 0
        
        with input_path.open('r', encoding='utf-8') as infile, \
             output_path.open('w', encoding='utf-8') as outfile:
            for line in infile:
                if not any(substring in line.strip().lower() for substring in disallowed):
                    outfile.write(line)
                    lines_kept += 1
                else:
                    lines_removed += 1
                    
        logger.info(f"Filtering complete. Saved to: {output_path}")
        logger.info(f"Lines kept: {lines_kept}, Lines removed: {lines_removed}")
    
    except Exception as e:
        logger.error(f"An error occurred while filtering: {e}")
        sys.exit(1)

def main() -> None:
    parser = argparse.ArgumentParser(description="Filter out words containing specific disallowed substrings.")
    parser.add_argument("input_file", type=Path, help="Path to the input file.")
    parser.add_argument("output_file", type=Path, help="Path to the output file.")
    
    args = parser.parse_args()
    filter_file(args.input_file, args.output_file)

if __name__ == "__main__":
    main()