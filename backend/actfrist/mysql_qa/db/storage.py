"""Bound qmark statements for PyMySQL; no dialect rewriting."""
import hashlib


def convert_placeholders(sql):
    """Translate unquoted qmarks and escape literal percents for interpolation."""
    result, index, quote, comment = [], 0, None, None
    while index < len(sql):
        char = sql[index]
        following = sql[index:index + 2]
        if char == '%':
            result.append('%%')
        elif comment:
            result.append(char)
            if comment == 'line' and char == '\n':
                comment = None
            elif comment == 'block' and following == '*/':
                result.append('/')
                index += 1
                comment = None
        elif quote:
            result.append(char)
            if char == '\\' and index + 1 < len(sql):
                index += 1
                result.append(sql[index].replace('%', '%%'))
            elif char == quote:
                if index + 1 < len(sql) and sql[index + 1] == quote:
                    result.append(quote)
                    index += 1
                else:
                    quote = None
        elif char in "'\"`":
            quote = char
            result.append(char)
        elif following == '/*':
            result.append(following)
            index += 1
            comment = 'block'
        elif char == '#' or (following == '--' and (index + 2 == len(sql) or sql[index + 2].isspace())):
            result.append(char)
            comment = 'line'
        else:
            result.append('%s' if char == '?' else char)
        index += 1
    return ''.join(result)


class StatementResult:
    """Buffered result retains fetch semantics after its driver cursor is closed."""
    def __init__(self, cursor):
        self.rowcount, self.lastrowid = cursor.rowcount, cursor.lastrowid
        self._rows = cursor.fetchall() if cursor.description else ()
        self._offset = 0

    def fetchone(self):
        if self._offset == len(self._rows):
            return None
        row = self._rows[self._offset]
        self._offset += 1
        return row

    def fetchall(self):
        rows = list(self._rows[self._offset:])
        self._offset = len(self._rows)
        return rows


class Transaction:
    def __init__(self, connection, database):
        self.connection, self.database = connection, database
        self._locks = []

    def execute(self, sql, args=()):
        with self.connection.cursor() as cursor:
            cursor.execute(convert_placeholders(sql), tuple(args))
            return StatementResult(cursor)

    def executemany(self, sql, rows):
        with self.connection.cursor() as cursor:
            cursor.executemany(convert_placeholders(sql), rows)
            return StatementResult(cursor)

    def acquire_lock(self, namespace, identifier, timeout=30):
        key = hashlib.sha256(f'{self.database}\0{namespace}\0{identifier}'.encode('utf-8')).hexdigest()
        row = self.execute('SELECT GET_LOCK(?,?) acquired', (key, timeout)).fetchone()
        if not row or row['acquired'] != 1:
            raise TimeoutError('MySQL transaction lock could not be acquired')
        self._locks.append(key)

    def release_locks(self):
        for key in reversed(self._locks):
            self.execute('SELECT RELEASE_LOCK(?) released', (key,))
        self._locks.clear()
