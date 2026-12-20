"""Standalone FAQ lesson; the web chat continues to RAG when no FAQ is accepted."""
import argparse
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


DEFAULT_QUESTION = '如何向 Python 列表添加元素？'

DEMO_FAQS = [
    {
        'id': 'faq-python-list-add',
        'chunk_id': 'chunk-python-list-1',
        'material_id': 'material-python',
        'subject': 'python',
        'question': DEFAULT_QUESTION,
        'answer': '可以使用 append() 在列表末尾添加元素，或使用 insert() 在指定位置添加元素。',
    },
    {
        'id': 'faq-java-interface',
        'chunk_id': 'chunk-java-interface-1',
        'material_id': 'material-java',
        'subject': 'java',
        'question': 'Java 接口有什么作用？',
        'answer': 'Java 接口定义方法签名，用于约束实现类的行为并支持多态。',
    },
]


def _print_hit(hit, started):
    if hit:
        print('匹配问题:', hit['question'])
        print('Softmax:', f"{hit['confidence']:.6f}")
        print('缓存命中:', hit.get('cache_hit', False))
        print('答案:', hit['answer'])
        print('引用分块:', hit['chunk_id'])
    else:
        print('FAQ 未找到达标答案；网页问答将继续进入 RAG。')
    print('耗时:', f'{time.perf_counter() - started:.3f} 秒')


def _run_questions(args, ask, default_subject=None):
    if args.question is not None:
        ask(args.question)
        return

    if not sys.stdin.isatty():
        if args.subject is None and default_subject is not None:
            args.subject = default_subject
            print(f'未指定学科，演示默认使用：{args.subject}')
        print(f'未提供 --question，自动执行演示问题：{DEFAULT_QUESTION}')
        ask(DEFAULT_QUESTION)
        return

    print('ActFrist MySQL FAQ 查询，输入 exit 退出。')
    while True:
        question = input('\n问题: ').strip()
        if question.lower() in {'exit', 'quit'}:
            break
        if question:
            ask(question)


def _run_demo(args):
    """没有 MySQL/Redis 时使用内存 FAQ，保留 BM25 + Softmax 查询流程。"""
    from actfrist.mysql_qa.retrieval.faq_search import FAQSearch

    def scoped_rows(subject=None, material_ids=None):
        return [
            row for row in DEMO_FAQS
            if (not subject or row['subject'] == subject)
            and (not material_ids or row['material_id'] in material_ids)
        ]

    def fetch_questions(subject=None, material_ids=None):
        return [row['question'] for row in scoped_rows(subject, material_ids)]

    def fetch_answer(question, subject=None, material_ids=None):
        matches = [
            row for row in scoped_rows(subject, material_ids)
            if row['question'] == question
        ]
        return dict(matches[0]) if len(matches) == 1 else None

    faq_search = FAQSearch(fetch_questions, fetch_answer)

    def ask(question):
        started = time.perf_counter()
        hit = faq_search.search(question, args.subject, args.material_id)
        _print_hit(hit, started)

    _run_questions(args, ask, default_subject='python')
    return 0


def _run_mysql(args, config):
    """使用真实 MySQL、Redis 和项目 Retrieval 的正式模式。"""
    from actfrist.base.logger import configure_logging
    from actfrist.mysql_qa.cache.redis_client import RetrievalCache
    from actfrist.retrieval import Retrieval
    from actfrist.storage import Storage

    configure_logging(config.app_data_dir)
    storage = Storage(config.app_data_dir, config=config)
    cache = RetrievalCache(config.redis_url, namespace=config.mysql_database)
    retrieval = Retrieval(storage, lambda: None, cache=cache)

    def ask(question):
        started = time.perf_counter()
        hit = retrieval.search_faq(question, args.subject, args.material_id)
        _print_hit(hit, started)

    try:
        _run_questions(args, ask)
    finally:
        # SQL connections are closed by Storage after every transaction.
        cache.client.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='ActFrist MySQL FAQ 查询')
    parser.add_argument('--question', help='查询一次后退出；不传时进入交互模式')
    parser.add_argument('--subject', help='限定学科，例如 python、java 或 ai')
    parser.add_argument('--material-id', action='append', default=[], help='限定资料，可重复传入')
    parser.add_argument(
        '--mode',
        choices=('auto', 'demo', 'mysql'),
        default='auto',
        help='auto: 有 MySQL 配置时连接数据库，否则使用本地演示',
    )
    args = parser.parse_args(argv)

    try:
        if args.mode == 'demo':
            print('运行模式：本地 FAQ 演示')
            return _run_demo(args)

        if args.mode == 'mysql':
            from actfrist.base.config import runtime_config
            print('运行模式：MySQL')
            return _run_mysql(args, runtime_config())

        from actfrist.base.config import runtime_config
        try:
            config = runtime_config()
        except Exception as error:
            print(f'MySQL 配置不可用，切换到本地 FAQ 演示：{error}')
            print('运行模式：本地 FAQ 演示')
            return _run_demo(args)

        print('运行模式：MySQL')
        return _run_mysql(args, config)
    except (EOFError, KeyboardInterrupt):
        print('\n已退出。')
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
