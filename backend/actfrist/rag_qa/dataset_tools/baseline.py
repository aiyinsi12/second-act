"""Offline Chinese TF-IDF/NB baseline; never replaces the running BERT model."""
import argparse
import hashlib
from pathlib import Path

from .data import LABELS, atomic_json, read_json, validate_records


def load_partitions(directory):
    directory = Path(directory)
    parts = {name: validate_records(read_json(directory / (name + '.json')))
             for name in ('train', 'validation', 'test')}
    all_rows = [row for rows in parts.values() for row in rows]
    validate_records(all_rows)
    seen_groups = set()
    for name, rows in parts.items():
        groups = {row['group_id'] for row in rows}
        if groups & seen_groups:
            raise ValueError('问题族跨分区，存在数据泄漏。')
        seen_groups.update(groups)
        if {row['label_id'] for row in rows} != {0, 1}:
            raise ValueError(f'{name}必须包含两个类别。')
    return parts


def metrics(model, rows):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
    expected = [row['label_id'] for row in rows]
    predicted = model.predict([row['query'] for row in rows])
    return {'accuracy': float(accuracy_score(expected, predicted)),
            'macro_f1': float(f1_score(expected, predicted, labels=[0, 1], average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(expected, predicted, labels=[0, 1]).tolist(),
            'classification_report': classification_report(expected, predicted, labels=[0, 1],
                target_names=list(LABELS), output_dict=True, zero_division=0)}


def train_baseline(directory, output):
    parts = load_partitions(directory)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('训练输出目录已存在内容，请使用新目录。')
    import joblib
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline

    candidates = []
    best, best_score, best_alpha = None, -1, None
    for alpha in (0.1, 0.5, 1.0):
        model = Pipeline([
            ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(1, 3), max_features=30000, sublinear_tf=True)),
            ('classifier', MultinomialNB(alpha=alpha)),
        ])
        model.fit([row['query'] for row in parts['train']], [row['label_id'] for row in parts['train']])
        validation = metrics(model, parts['validation'])
        candidates.append({'alpha': alpha, 'validation_macro_f1': validation['macro_f1']})
        if validation['macro_f1'] > best_score:
            best, best_score, best_alpha = model, validation['macro_f1'], alpha
    report = {'model': 'Chinese char TF-IDF + MultinomialNB', 'sklearn_version': sklearn.__version__,
              'label_mapping': {str(index): label for index, label in enumerate(LABELS)},
              'train_rows': len(parts['train']), 'validation_rows': len(parts['validation']),
              'test_rows': len(parts['test']), 'selected_alpha': best_alpha,
              'selection': 'validation macro-F1; TF-IDF fit on train only',
              'candidates': candidates, 'validation': metrics(best, parts['validation']),
              'test': metrics(best, parts['test']),
              'online_bert_replaced': False,
              'input_sha256': {name: hashlib.sha256((Path(directory) / (name + '.json')).read_bytes()).hexdigest()
                               for name in parts}}
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'classifier.joblib.tmp'
    joblib.dump(best, temporary)
    temporary.replace(output / 'classifier.joblib')
    atomic_json(output / 'metrics.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description='训练离线中文查询分类基线，不替换在线BERT')
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        report = train_baseline(args.dataset, args.output)
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        parser.exit(1, str(error) + '\n')
    print(f'训练完成：train={report["train_rows"]} validation={report["validation_rows"]} test={report["test_rows"]}')
    print(f'测试集accuracy={report["test"]["accuracy"]:.4f} macro_f1={report["test"]["macro_f1"]:.4f}')
    print(f'模型与指标：{args.output.resolve()}')


if __name__ == '__main__':
    main()
