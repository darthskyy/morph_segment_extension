import argparse
import logging
import re
import sys
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# regex for "n" followed by a capital letter 
# (removing words that might have been concatenated after new line)
CONCATENATION_REGEX = re.compile(r"(.*)n([A-Z].*)")
LANGUAGES = ["nbl", "nso", "sot", "ssw", "tsn", "tso", "ven", "xho", "zul"]

def separate_words(infile_path: Path, outfile_path: Path, iterations: int = 3) -> None:
    """
    Separates words that were mistakenly concatenated due to removed newlines.
    
    Args:
        infile_path (Path): Path to the input file.
        outfile_path (Path): Path to save the separated words.
        iterations (int): Number of times to recursively apply the regex separation.
    """
    if not infile_path.exists():
        logger.error(f"Input file does not exist: {infile_path}")
        sys.exit(1)

    try:
        logger.info(f"Reading from {infile_path}")
        with infile_path.open("r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        total_lines_init = len(lines)
        
        for _ in range(iterations):
            out_lines = []
            for line in lines:
                match = CONCATENATION_REGEX.match(line)
                if match:
                    # Keep fragments longer than 3 characters to avoid meaningless parts
                    if len(match.group(1)) > 3:
                        out_lines.append(match.group(1))
                    if len(match.group(2)) > 3:
                        out_lines.append(match.group(2))
                else:
                    out_lines.append(line)
            lines = out_lines

        # Ensure output directory exists
        outfile_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Writing separated words to {outfile_path}")
        with outfile_path.open("w", encoding="utf-8") as f:
            for out_line in out_lines:
                f.write(f"{out_line}\n")
                
        logger.info(f"Separation complete. Initial lines: {total_lines_init}, Final lines: {len(out_lines)}")

    except Exception as e:
        logger.error(f"An error occurred while separating words: {e}")
        sys.exit(1)

def main() -> None:
    parser = argparse.ArgumentParser(description="Separate improperly concatenated words.")
    parser.add_argument("input_file", type=Path, help="Path to the input file.")
    parser.add_argument("output_file", type=Path, help="Path to the output file.")
    parser.add_argument("--iterations", type=int, default=3, help="Number of separation iterations (default: 3).")
    
    args = parser.parse_args()
    separate_words(args.input_file, args.output_file, args.iterations)

if __name__ == "__main__":
    main()