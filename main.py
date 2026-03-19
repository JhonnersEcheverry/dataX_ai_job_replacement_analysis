from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datax_analysis.pipeline import run_pipeline


if __name__ == "__main__":
    results = run_pipeline()
    print("Pipeline completed.")
    print(f"Raw data: {results['raw_data_path']}")
    print(f"Processed data: {results['processed_data_path']}")
    print(f"Report: {results['report_path']}")
    print(f"Notebook: {results['notebook_path']}")
