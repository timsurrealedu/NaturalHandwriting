"""Atomic local files. References and model assets never enter a Slate export."""
import json
import os
from pathlib import Path
import tempfile
import threading
import uuid

from .schema import identifier


def data_root():
    override = os.environ.get('NATURAL_HANDWRITING_DATA')
    if override:
        return Path(override).expanduser().resolve()
    base = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.local' / 'share'))
    return base / 'NaturalHandwriting'


class Store:
    def __init__(self, root=None):
        self.root = Path(root or data_root())
        for directory in ('profiles', 'notebooks', 'models'):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    @staticmethod
    def write(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
        try:
            with os.fdopen(handle, 'w', encoding='utf-8') as stream:
                json.dump(value, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def get(self, kind, key):
        if kind not in ('profiles', 'notebooks'):
            raise ValueError('Unknown collection.')
        path = self.root / kind / identifier(key) / 'document.json'
        if not path.is_file():
            raise FileNotFoundError('This profile or notebook could not be found.')
        return json.loads(path.read_text(encoding='utf-8'))

    def put(self, kind, value):
        with self.lock:
            self.write(self.root / kind / identifier(value['id']) / 'document.json', value)

    def list(self, kind):
        items = []
        for path in (self.root / kind).glob('*/document.json'):
            try:
                items.append(json.loads(path.read_text(encoding='utf-8')))
            except (OSError, ValueError):
                continue
        return sorted(items, key=lambda x: x.get('updatedAt', x.get('createdAt', 0)), reverse=True)

    def new_id(self):
        return str(uuid.uuid4())
