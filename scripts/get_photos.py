"""Download only the train + val photos out of the team's dataset.zip on Google Drive (about 3.8 GB instead of 8.6).

    python get_photos.py <Drive file id of dataset.zip> <folder with splits.json> <output folder> [--only scene_0009]

Nothing else in the zip is fetched: test scenes and label files are skipped. Run it again to continue after a break.
"""
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

URL = 'https://drive.usercontent.google.com/download?id=' + sys.argv[1] + '&export=download&confirm=t'
STEP = 16 << 20


class Remote(io.RawIOBase):
    """A file on the web, read in 16 MB pieces."""
    def __init__(self):
        self.pos, self.cache = 0, {}
        self.size = int(self.ask(0, 0)[1].split('/')[1])

    def ask(self, a, b):
        for k in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b}'}), timeout=60) as r:
                    if r.status != 206:
                        raise OSError(f'Drive did not send a part of the file (status {r.status}); maybe its daily limit is reached')
                    data = r.read()
                    assert len(data) == b - a + 1, 'cut off'
                    return data, r.headers['Content-Range']
            except Exception as e:
                if k == 5:
                    raise
                print('  retry:', e, flush=True)
                time.sleep(5 * (k + 1))

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o + (0, self.pos, self.size)[w]
        return self.pos

    def readinto(self, b):
        i = self.pos // STEP
        if self.pos >= self.size:
            return 0
        if i not in self.cache:
            while len(self.cache) > 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = self.ask(i * STEP, min((i + 1) * STEP, self.size) - 1)[0]
        part = self.cache[i][self.pos - i * STEP:][:len(b)]
        b[:len(part)] = part
        self.pos += len(part)
        return len(part)


split = json.load(open(os.path.join(sys.argv[2], 'splits.json')))
want = (set(split['train']) | set(split['val'])) - set(split['test'])
if '--only' in sys.argv:
    want &= {sys.argv[sys.argv.index('--only') + 1]}
z = zipfile.ZipFile(io.BufferedReader(Remote(), 1 << 16))
todo = []
for i in z.infolist():
    m = re.fullmatch(r'dataset/(Person\d/(scene_\d{4})/camera/frame_\d{6}\.jpg)', i.filename)
    if m and m[2] in want:
        todo.append((i, os.path.join(sys.argv[3], m[1])))
todo.sort(key=lambda t: t[0].header_offset)
t0, got = time.time(), 0
for n, (i, out) in enumerate(todo, 1):
    if not (os.path.exists(out) and os.path.getsize(out) == i.file_size):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + '.part', 'wb') as f:
            f.write(z.read(i))                                      # z.read also checks the checksum
        os.replace(out + '.part', out)
        got += i.file_size
    if n % 500 == 0 or n == len(todo):
        print(f'{n}/{len(todo)} photos, {got / 1e9:.2f} GB, {time.time() - t0:.0f} s', flush=True)
print('DONE', len(todo), 'photos,', len({t[1].split('camera')[0] for t in todo}), 'scenes')
