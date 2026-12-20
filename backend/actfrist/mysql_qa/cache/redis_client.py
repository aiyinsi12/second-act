"""Redis is optional acceleration, never a source of record."""
import hashlib
import json
import logging
import uuid

logger = logging.getLogger(__name__)


class RetrievalCache:
    def __init__(self, url, namespace='actfrist', client=None):
        if client is None:
            from redis import Redis
            client = Redis.from_url(url, decode_responses=True, socket_connect_timeout=1,
                                    socket_timeout=1)
        self.client, self.namespace = client, namespace
        self._version_key = f'{namespace}:corpus-generation'
        self._dirty = False

    def generation(self):
        try:
            if self._dirty:
                self.client.set(self._version_key,uuid.uuid4().hex)
                self._dirty = False
            version = self.client.get(self._version_key)
            if version is None:
                self.client.set(self._version_key,uuid.uuid4().hex,nx=True)
                version = self.client.get(self._version_key)
            return version
        except Exception as error:
            logger.warning('Redis corpus generation degraded (%s)',type(error).__name__)
            return None

    def _key(self,kind,query,subject,ids,limit,version=None):
        version = version if version is not None else self.generation()
        if version is None:
            raise ConnectionError('Redis corpus generation unavailable')
        value = json.dumps([version,kind,query,subject,sorted(set(ids or [])),limit],
                           ensure_ascii=False,separators=(',',':'))
        return self.namespace+':lookup:'+hashlib.sha256(value.encode()).hexdigest()

    def get(self,kind,query,subject,ids,limit=None):
        try:
            value = self.client.get(self._key(kind,query,subject,ids,limit))
            return json.loads(value) if value is not None else None
        except Exception as error:
            logger.warning('Redis cache degraded; reading SQL/Milvus (%s)',type(error).__name__)
            return None

    def set(self,kind,query,subject,ids,value,limit=None):
        try:
            self.client.set(self._key(kind,query,subject,ids,limit),json.dumps(value),ex=300)
        except Exception as error:
            logger.warning('Redis cache write degraded (%s)',type(error).__name__)

    def invalidate(self):
        try:
            # Random epochs also prevent stale key reuse after Redis eviction/restart.
            self.client.set(self._version_key,uuid.uuid4().hex)
            self._dirty = False
        except Exception as error:
            self._dirty = True
            logger.warning('Redis invalidation degraded (%s)',type(error).__name__)

    def set_if_current(self,kind,query,subject,ids,value,limit,generation):
        # A long CPU/model request cannot publish old rankings under a newer corpus epoch.
        if generation is None:
            return
        try:
            key = self._key(kind,query,subject,ids,limit,generation)
            self.client.eval('''if redis.call('GET',KEYS[1]) == ARGV[1] then
                redis.call('SET',KEYS[2],ARGV[2],'EX',ARGV[3]); return 1 else return 0 end''',
                2,self._version_key,key,generation,json.dumps(value),300)
        except Exception as error:
            logger.warning('Redis conditional cache write degraded (%s)',type(error).__name__)
