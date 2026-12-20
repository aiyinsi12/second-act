"""Train/evaluate the offline baseline without changing deployed BERT weights."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))

from actfrist.rag_qa.dataset_tools.baseline import main


if __name__ == '__main__':
    main()
