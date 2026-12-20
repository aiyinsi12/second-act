"""Local maintenance CLI; source paths never execute code."""
import argparse
import json
import time
import httpx


def main():
    parser = argparse.ArgumentParser(description='ActFrist 数据维护')
    commands = parser.add_subparsers(dest='command', required=True)
    seed = commands.add_parser('seed', help='导入演示资料，重复执行会去重')
    seed.add_argument('--source', required=True)
    reindex = commands.add_parser('reindex', help='通过运行中的单实例服务补建索引')
    reindex.add_argument('--app-url', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    if args.command == 'seed':
        from .main import create_app
        application = create_app()
        application.state.db.initialize()
        application.state.materials.seed(args.source)
        result = application.state.learning.stats()
    else:
        # All index/delete/reset work shares the running server's lifecycle lock.
        # A second CLI process must never load another encoder or revive deleted vectors.
        with httpx.Client(base_url=args.app_url.rstrip('/')+'/api/v1/', timeout=600) as client:
            response = client.get('materials')
            response.raise_for_status()
            pending = {row['id'] for row in response.json()['items'] if row['status']!='ready'}
            for material_id in pending:
                response = client.post(f'materials/{material_id}/reindex', params={'reset':'false'})
                if response.status_code!=404:
                    response.raise_for_status()
            deadline = time.monotonic()+1800
            while pending:
                response = client.get('materials')
                response.raise_for_status()
                rows = {row['id']:row for row in response.json()['items']}
                pending = {identifier for identifier in pending if identifier in rows and rows[identifier]['status']!='ready'}
                if any(rows[identifier]['error'] for identifier in pending):
                    raise RuntimeError('资料索引失败，请在资料库检查错误并重试。')
                if time.monotonic()>deadline:
                    raise TimeoutError('索引尚未完成，请在资料库继续查看进度。')
                if pending:
                    time.sleep(2)
            response = client.get('stats')
            response.raise_for_status()
            result = response.json()
    print(json.dumps(result, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
