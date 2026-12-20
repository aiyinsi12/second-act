"""Rule/model hybrid generation with bounded calls and resumable checkpoints."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .data import LABELS, atomic_json, export_dataset, query_key, read_json, record, validate_records
from .rules import rule_samples


@dataclass(frozen=True)
class GenerationConfig:
    total: int = 6000
    mode: str = 'rule'
    seed: int = 42
    model: str | None = None
    version: int = 1


class GenerationIncomplete(RuntimeError):
    pass


def parse_queries(raw):
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    try:
        values = json.loads(text)
    except json.JSONDecodeError:
        # Some local models emit one valid JSON array per line. Accept only
        # complete JSON lines; never extract quoted fragments from prose.
        values = []
        for line in text.splitlines():
            if line.strip():
                item = json.loads(line)
                if isinstance(item, str):
                    values.append(item)
                elif isinstance(item, list):
                    values.extend(item)
                else:
                    raise ValueError('JSON行必须为问题字符串或字符串数组。')
    if not isinstance(values, list) or not values or any(not isinstance(value, str) for value in values):
        raise ValueError('模型必须返回非空的JSON字符串数组。')
    return values


def prompt_for(label_id, anchor, count, attempt):
    meaning = ('独立的概念、代码或数学问题，不依赖用户资料。' if label_id == 0 else
               '依赖用户上传或选中的资料进行学习、备考、来源查询的问题。')
    return (f'你在生成ActFrist学习与备考助手的离线分类数据。类别：{LABELS[label_id]}\n'
            f'类别含义：{meaning}\n主题问题：{anchor["query"]}\n'
            f'请围绕同一主题生成{count}个自然、不同的中文用户问题，每条6至256字符。'
            f'这是第{attempt}批，请改变表达方式和提问角度。不得输出答案、编号、标签或解释。'
            '全部问题合在一个JSON字符串数组中，不要每行单独生成数组，'
            '例如["第一个完整问题？","第二个完整问题？"]。')


async def generate_dataset(directory, config, invoke=None, resume=False, batch_size=8,
                           max_attempts=2000, timeout=90, delay=0.25, progress=None):
    if (type(config.total) is not int or config.total < 24 or config.total % 2
            or config.mode not in ('rule', 'hybrid') or (config.mode == 'hybrid' and config.total % 4)):
        raise ValueError('总量至少24且为偶数；混合模式总量必须为4的倍数。')
    if batch_size < 1 or max_attempts < 1 or timeout <= 0 or delay < 0:
        raise ValueError('批量、尝试上限和超时必须为正数，间隔不得为负数。')
    per_label = config.total // 2
    rule_quota = per_label if config.mode == 'rule' else per_label // 2
    pools = {label: rule_samples(label, rule_quota, config.seed) for label in (0, 1)}
    directory = Path(directory).resolve()
    checkpoint_path = directory / 'checkpoint.json'
    configuration = asdict(config)
    if resume:
        state = read_json(checkpoint_path)
        if not isinstance(state, dict) or state.get('config') != configuration:
            raise ValueError('检查点配置与当前生成参数不一致。')
        rows = validate_records(state.get('records'), allow_empty=True)
    else:
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError('输出目录已存在内容；请换新目录或使用--resume。')
        directory.mkdir(parents=True, exist_ok=True)
        rows = []
        state = {'config': configuration, 'records': rows, 'attempts': {'0': 0, '1': 0}, 'complete': False}
    counts = Counter((row['label_id'], row['source']) for row in rows)
    for label in (0, 1):
        if counts[label, 'rule'] > rule_quota or counts[label, 'model'] > per_label - rule_quota:
            raise ValueError('检查点数量超过目标配额。')
    seen = {query_key(row['query']) for row in rows}

    def save():
        state['records'] = rows
        atomic_json(checkpoint_path, state)

    def report(message):
        if progress:
            progress(message)

    save()
    for label in (0, 1):
        for item in pools[label]:
            key = query_key(item['query'])
            if counts[label, 'rule'] < rule_quota and key not in seen:
                rows.append(item)
                seen.add(key)
                counts[label, 'rule'] += 1
        if counts[label, 'rule'] != rule_quota:
            raise ValueError('检查点规则样本与当前候选冲突。')
        save()
        atomic_json(directory / f'rule_{label}.json', [row for row in rows if row['label_id'] == label and row['source'] == 'rule'])
        report(f'规则 {LABELS[label]}: {counts[label, "rule"]}/{rule_quota}')

    for label in (0, 1):
        needed = per_label - rule_quota
        attempts = 0
        while counts[label, 'model'] < needed:
            if invoke is None:
                raise GenerationIncomplete('模型阶段尚未完成，需要配置生成模型；规则样本已保存。')
            if attempts >= max_attempts:
                raise GenerationIncomplete(f'{LABELS[label]}模型阶段达到尝试上限，进度已保存，可使用--resume继续。')
            attempts += 1
            state['attempts'][str(label)] += 1
            anchor = pools[label][(state['attempts'][str(label)] - 1) % len(pools[label])]
            count = min(batch_size, needed - counts[label, 'model'])
            try:
                raw = await asyncio.wait_for(invoke(prompt_for(label, anchor, count, state['attempts'][str(label)])), timeout)
                values = parse_queries(raw)
                accepted = 0
                # Limit provider output processing as well as requested batch size.
                for query in values[:batch_size * 4]:
                    try:
                        item = record(query, label, 'model', anchor['group_id'])
                    except ValueError:
                        continue
                    key = query_key(item['query'])
                    if key not in seen:
                        rows.append(item)
                        seen.add(key)
                        counts[label, 'model'] += 1
                        accepted += 1
                    if accepted == count:
                        break
                state.pop('last_error_type', None)
            except Exception as error:
                # Raw provider errors can include credentials or request content.
                state['last_error_type'] = type(error).__name__
            save()
            report(f'模型 {LABELS[label]}: {counts[label, "model"]}/{needed}，尝试{attempts}/{max_attempts}')
            if counts[label, 'model'] < needed and delay:
                await asyncio.sleep(delay)
        atomic_json(directory / f'category_{label}.json', [row for row in rows if row['label_id'] == label])
    manifest = export_dataset(directory, rows, config.seed)
    state['complete'] = True
    save()
    report(f'完成: {len(rows)}条，输出目录 {directory}')
    return manifest


async def run_cli(args):
    invoke, identity = None, None
    if args.mode == 'hybrid':
        from ...base.config import runtime_config
        from ...model_router import LangChainDriver, Settings
        runtime = runtime_config(args.data_dir)
        settings = Settings(runtime.app_data_dir, {'ollama_base_url': runtime.ollama_base_url,
                                                  'ollama_model': runtime.ollama_model}).snapshot()
        driver = LangChainDriver(args.provider, settings)
        identity = args.provider + ':' + settings['ollama_model' if args.provider == 'ollama' else 'chat_model']

        async def invoke(prompt):
            return await driver.text([{'role': 'user', 'content': prompt}], max_tokens=1800)

    config = GenerationConfig(total=args.total, mode=args.mode, seed=args.seed, model=identity)
    return await generate_dataset(args.output, config, invoke=invoke, resume=args.resume, batch_size=args.batch_size,
                                  max_attempts=args.max_attempts, timeout=args.timeout, delay=args.delay,
                                  progress=lambda message: print(message, flush=True))


def main():
    parser = argparse.ArgumentParser(description='ActFrist离线查询分类数据集生成')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--total', type=int, default=6000)
    parser.add_argument('--mode', choices=('rule', 'hybrid'), default='rule')
    parser.add_argument('--provider', choices=('ollama', 'openai'), default='ollama')
    parser.add_argument('--data-dir')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-attempts', type=int, default=2000)
    parser.add_argument('--timeout', type=float, default=90)
    parser.add_argument('--delay', type=float, default=0.25)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    try:
        asyncio.run(run_cli(args))
    except (ValueError, FileExistsError, GenerationIncomplete) as error:
        parser.exit(1, str(error) + '\n')
    except KeyboardInterrupt:
        parser.exit(130, '生成已中断，已完成批次保存在检查点中。\n')
    except Exception as error:
        from ...model_router import safe_error
        parser.exit(1, safe_error(error) + '\n')


if __name__ == '__main__':
    main()
