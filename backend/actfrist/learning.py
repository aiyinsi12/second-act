"""Quiz generation and transactional grading; solutions remain server-side."""
import json

from .cloud import CloudError
from .storage import dumps, now, uid


class Learning:
    def __init__(self, storage, retrieval, get_provider):
        self.db, self.retrieval, self.get_provider = storage, retrieval, get_provider

    async def generate(self, subject, material_ids, difficulty, topic):
        provider = self.get_provider()
        candidates = self.retrieval.candidates(subject, material_ids)
        if not candidates:
            raise CloudError('所选学科或资料没有可用内容，请先导入资料。', 409)
        if topic:
            citations = await self.retrieval.search(topic, subject, material_ids)
        else:
            # Spread passages across the chosen material, rather than always selecting the beginning.
            step = max(1, len(candidates) // 6)
            citations = [{k: row[k] for k in ('id', 'material_id', 'material_name', 'subject', 'text', 'locator')}
                         for row in candidates[::step][:6]]
        if not citations:
            raise CloudError('所选资料没有找到该主题的依据，请更换主题。', 409)
        allowed = {citation['id']: citation for citation in citations}
        data = None
        for attempt in range(2):
            try:
                data = await provider.quiz(citations, difficulty, topic)
                self.validate(data, allowed)
                break
            except CloudError:
                if attempt == 1:
                    raise
            except (ValueError, TypeError, KeyError) as error:
                if attempt == 1:
                    raise CloudError('出题结果未通过校验，请调整主题或稍后重试。') from error
        quiz_id = uid()
        created = now()
        with self.db.connect() as connection:
            connection.execute('INSERT INTO quizzes VALUES (?,?,?,?,?)',
                               (quiz_id, data['title'].strip(), subject, difficulty, created))
            for ordinal, item in enumerate(data['questions']):
                question_id = uid()
                sources = [allowed[item_id] for item_id in dict.fromkeys(item['citation_ids'])]
                connection.execute('INSERT INTO questions VALUES (?,?,?,?,?,?,?)',
                    (question_id, subject, item['question'].strip(), dumps(item['options']), item['correct_index'],
                     item['explanation'].strip(), dumps(sources)))
                connection.execute('INSERT INTO quiz_questions VALUES (?,?,?)', (quiz_id, question_id, ordinal))
        return self.quiz(quiz_id)

    @staticmethod
    def validate(data, allowed):
        if not isinstance(data, dict) or not isinstance(data.get('title'), str) or not data['title'].strip():
            raise ValueError('Invalid title')
        questions = data.get('questions')
        if not isinstance(questions, list) or len(questions) != 5:
            raise ValueError('Five questions required')
        seen = set()
        for item in questions:
            if not isinstance(item, dict):
                raise ValueError('Invalid question')
            question = item.get('question')
            options = item.get('options')
            index = item.get('correct_index')
            explanation = item.get('explanation')
            refs = item.get('citation_ids')
            if not isinstance(question, str) or not question.strip() or question.strip() in seen:
                raise ValueError('Invalid or duplicate question')
            seen.add(question.strip())
            if (not isinstance(options, list) or len(options) != 4 or
                any(not isinstance(option, str) or not option.strip() for option in options) or
                len({option.strip() for option in options}) != 4):
                raise ValueError('Four distinct options required')
            if type(index) is not int or not 0 <= index <= 3:
                raise ValueError('Single correct option required')
            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError('Explanation required')
            if not isinstance(refs, list) or not refs or any(ref not in allowed for ref in refs):
                raise ValueError('Unknown citation')

    def questions(self, quiz_id):
        rows = self.db.all('''SELECT q.* FROM quiz_questions qq JOIN questions q ON q.id=qq.question_id
                              WHERE qq.quiz_id=? ORDER BY qq.ordinal''', (quiz_id,))
        for row in rows:
            row['options'] = json.loads(row['options'])
            row['citations'] = json.loads(row['citations'])
        return rows

    def quiz(self, quiz_id):
        quiz = self.db.one('SELECT * FROM quizzes WHERE id=?', (quiz_id,))
        if not quiz:
            return None
        quiz['questions'] = [{k: item[k] for k in ('id', 'question', 'options', 'citations')}
                             for item in self.questions(quiz_id)]
        return quiz

    def list_quizzes(self):
        return self.db.all('''SELECT q.*,count(qq.question_id) question_count FROM quizzes q
                  LEFT JOIN quiz_questions qq ON qq.quiz_id=q.id GROUP BY q.id ORDER BY q.created_at DESC''')

    def submit(self, quiz_id, submission_id, answers):
        # Serialize the idempotence check and score writes in one transaction.
        with self.db.connect() as connection:
            connection.acquire_lock('submission', submission_id)
            previous = connection.execute('SELECT quiz_id,result FROM attempts WHERE submission_id=?', (submission_id,)).fetchone()
            if previous:
                if previous['quiz_id'] != quiz_id:
                    raise CloudError('该提交编号已用于其他练习。', 409)
                return json.loads(previous['result'])
            quiz = connection.execute('SELECT id FROM quizzes WHERE id=?', (quiz_id,)).fetchone()
            if not quiz:
                raise CloudError('练习不存在。', 404)
            rows = connection.execute('''SELECT q.* FROM quiz_questions qq JOIN questions q ON q.id=qq.question_id
                                         WHERE qq.quiz_id=? ORDER BY qq.ordinal''', (quiz_id,)).fetchall()
            question_ids = {row['id'] for row in rows}
            if any(key not in question_ids for key in answers):
                raise CloudError('提交包含不属于该练习的题目。', 422)
            results, correct_count = [], 0
            timestamp = now()
            for question in rows:
                selected = answers.get(question['id'])
                correct = selected == question['correct_index']
                correct_count += int(correct)
                results.append({'question_id': question['id'], 'question': question['question'],
                                'options': json.loads(question['options']), 'selected': selected,
                                'correct_index': question['correct_index'], 'correct': correct,
                                'explanation': question['explanation'], 'citations': json.loads(question['citations'])})
                if correct:
                    connection.execute('UPDATE wrong_book SET mastered=1,updated_at=? WHERE question_id=?',
                                       (timestamp, question['id']))
                else:
                    connection.execute('''INSERT INTO wrong_book (id,question_id,selected,wrong_count,mastered,updated_at)
                       VALUES (?,?,?,?,?,?) ON DUPLICATE KEY UPDATE selected=VALUES(selected),
                       wrong_count=wrong_book.wrong_count+1,mastered=0,updated_at=VALUES(updated_at)''',
                       (uid(), question['id'], selected, 1, 0, timestamp))
            result = {'id': uid(), 'quiz_id': quiz_id, 'correct': correct_count,
                      'total': len(rows), 'accuracy': correct_count / len(rows) if rows else 0, 'results': results}
            connection.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?)',
                (result['id'], quiz_id, submission_id, correct_count, len(rows), dumps(result), timestamp))
            return result

    def wrong_book(self, subject=None):
        where, args = ('WHERE q.subject=?', (subject,)) if subject else ('', ())
        rows = self.db.all(f'''SELECT w.id,w.question_id,w.selected,w.wrong_count,w.mastered,w.updated_at,
                        q.question,q.subject,q.options,q.correct_index,q.explanation,q.citations
                        FROM wrong_book w JOIN questions q ON q.id=w.question_id {where}
                        ORDER BY w.mastered,w.updated_at DESC''', args)
        for row in rows:
            row['mastered'] = bool(row['mastered'])
            row['options'] = json.loads(row['options'])
            row['citations'] = json.loads(row['citations'])
        return rows

    def practice(self, wrong_id):
        row = self.db.one('''SELECT w.question_id,q.subject FROM wrong_book w
                            JOIN questions q ON q.id=w.question_id WHERE w.id=?''', (wrong_id,))
        if not row:
            raise CloudError('错题不存在。', 404)
        quiz_id = uid()
        with self.db.connect() as connection:
            connection.execute('INSERT INTO quizzes VALUES (?,?,?,?,?)', (quiz_id, '错题巩固练习', row['subject'], 'medium', now()))
            connection.execute('INSERT INTO quiz_questions VALUES (?,?,?)', (quiz_id, row['question_id'], 0))
        return self.quiz(quiz_id)

    def stats(self):
        result = {}
        for key, query in {'materials': 'SELECT count(*) n FROM materials', 'faq_count': 'SELECT count(*) n FROM faq',
                           'chunks': 'SELECT count(*) n FROM chunks', 'indexed_chunks': 'SELECT coalesce(sum(indexed),0) n FROM chunks',
                           'sessions': 'SELECT count(*) n FROM sessions', 'attempts': 'SELECT count(*) n FROM attempts',
                           'unmastered': 'SELECT count(*) n FROM wrong_book WHERE mastered=0'}.items():
            result[key] = self.db.one(query)['n']
        sums = self.db.one('SELECT coalesce(sum(total),0) answered,coalesce(sum(correct),0) correct FROM attempts')
        result.update(sums)
        result['accuracy'] = sums['correct'] / sums['answered'] if sums['answered'] else 0
        result['by_subject'] = self.db.all('''SELECT q.subject,sum(a.total) answered,sum(a.correct) correct
                         FROM attempts a JOIN quizzes q ON q.id=a.quiz_id GROUP BY q.subject''')
        for row in result['by_subject']:
            row['accuracy'] = row['correct'] / row['answered'] if row['answered'] else 0
        result['recent_activity'] = self.db.all('''SELECT a.id,q.title,a.correct,a.total,a.created_at FROM attempts a
                          JOIN quizzes q ON q.id=a.quiz_id ORDER BY a.created_at DESC LIMIT 8''')
        return result
