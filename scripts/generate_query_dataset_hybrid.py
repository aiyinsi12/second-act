"""Run from the repository root with the existing ActFrist virtual environment."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))

from actfrist.rag_qa.dataset_tools.generate import main


if __name__ == '__main__':
    main()
