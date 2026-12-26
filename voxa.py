#!/usr/bin/env python3
"""Voxa - local text-to-speech and voice cloning studio.

Runs on your own computer. Open it on the PC, or on a phone on the same Wi-Fi with --lan.
Stock voices: Microsoft Edge neural voices via the edge-tts package (needs internet, 400+ voices).
Voice cloning: Coqui XTTS v2 (runs offline after a one-time model download, about 1.8 GB).
"""
import argparse, asyncio, hmac, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time, uuid, wave, webbrowser, math, struct
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

HERE = Path(__file__).resolve().parent
FAKE = os.environ.get('VOXA_FAKE') == '1'
XTTS_LANGS = {'en':'English','es':'Spanish','fr':'French','de':'German','it':'Italian','pt':'Portuguese','pl':'Polish','tr':'Turkish','ru':'Russian','nl':'Dutch','cs':'Czech','ar':'Arabic','zh-cn':'Chinese','ja':'Japanese','hu':'Hungarian','ko':'Korean','hi':'Hindi'}
MAX_UPLOAD = 200 * 1024 * 1024

DATA = HERE / 'voxa_data'
TOKEN = secrets.token_urlsafe(18)
JOBS = {}
JLOCK = threading.Lock()
GEN_LOCK = threading.Lock()
_tts = {'obj': None, 'device': None}
_edge_voices = {'list': None}


def log(*a):
    print(*a, flush=True)


def ffmpeg_path():
    p = shutil.which('ffmpeg')
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def have(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def device():
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def slug(s):
    s = re.sub(r'[^A-Za-z0-9 _.-]+', '', s).strip()[:40]
    return s or 'Voice'


# ---------------- jobs ----------------
def new_job(kind):
    jid = uuid.uuid4().hex[:12]
    with JLOCK:
        JOBS[jid] = {'id': jid, 'kind': kind, 'state': 'running', 'progress': 0.0, 'msg': '', 'log': [], 'result': None, 'error': None, 't0': time.time()}
    return JOBS[jid]


def finish(job, **kw):
    job.update(kw)


# ---------------- voices ----------------
def voices_dir():
    d = DATA / 'voices'
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_clones():
    out = []
    for d in sorted(voices_dir().iterdir()):
        m = d / 'meta.json'
        if m.exists():
            try:
                out.append(json.loads(m.read_text('utf-8')))
            except Exception:
                pass
    return out


def run_ffmpeg(args):
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError('ffmpeg was not found. Run Start Voxa again so it can install it.')
    r = subprocess.run([ff, '-y', '-hide_banner', '-loglevel', 'error'] + args, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-300:] or 'ffmpeg failed')


def make_clone(name, raw_path):
    vid = uuid.uuid4().hex[:10]
    d = voices_dir() / vid
    d.mkdir()
    ref = d / 'ref.wav'
    try:
        # mono, 24 kHz, loudness normalised, at most 45 seconds
        run_ffmpeg(['-i', str(raw_path), '-t', '45', '-ac', '1', '-ar', '24000', '-af', 'highpass=f=60,loudnorm=I=-20:TP=-2', str(ref)])
        with wave.open(str(ref)) as w:
            secs = w.getnframes() / float(w.getframerate())
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    meta = {'id': vid, 'name': name, 'seconds': round(secs, 1), 'created': int(time.time())}
    (d / 'meta.json').write_text(json.dumps(meta), 'utf-8')
    return meta


def edge_voice_list():
    if _edge_voices['list'] is not None:
        return _edge_voices['list']
    cache = DATA / 'edge_voices.json'
    if FAKE:
        v = [{'id': 'fake-en-A', 'name': 'Ava (demo)', 'lang': 'en-US', 'gender': 'Female'}, {'id': 'fake-ur-A', 'name': 'Asad (demo)', 'lang': 'ur-PK', 'gender': 'Male'}]
        _edge_voices['list'] = v
        return v
    try:
        import edge_tts
        raw = asyncio.run(edge_tts.list_voices())
        v = [{'id': x['ShortName'], 'name': x['ShortName'].split('-', 2)[-1].replace('Neural', ''), 'lang': x['Locale'], 'gender': x.get('Gender', '')} for x in raw]
        v.sort(key=lambda x: (x['lang'], x['name']))
        DATA.mkdir(exist_ok=True)
        cache.write_text(json.dumps(v), 'utf-8')
        _edge_voices['list'] = v
        return v
    except Exception as e:
        log('Could not fetch stock voices:', e)
        if cache.exists():
            v = json.loads(cache.read_text('utf-8'))
            _edge_voices['list'] = v
            return v
        return []


# ---------------- synthesis ----------------
def split_text(text, limit=230):
    text = re.sub(r'[ \t]+', ' ', text.strip())
    parts, cur = [], ''
    for sent in re.split(r'(?<=[.!?\u061f\u0964])\s+|\n+', text):
        sent = sent.strip()
        if not sent:
            continue
        while len(sent) > limit:
            cut = sent.rfind(',', 0, limit)
            cut = cut if cut > 60 else sent.rfind(' ', 0, limit)
            cut = cut if cut > 0 else limit
            parts.append(sent[:cut + 1].strip())
            sent = sent[cut + 1:].strip()
        if len(cur) + len(sent) + 1 <= limit:
            cur = (cur + ' ' + sent).strip()
        else:
            if cur:
                parts.append(cur)
            cur = sent
    if cur:
        parts.append(cur)
    return parts


def fake_wave(path, text, speed=1.0):
    sr = 24000
    secs = max(0.6, min(30, len(text) * 0.06 / speed))
    n = int(sr * secs)
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            t = i / sr
            v = 0.25 * math.sin(2 * math.pi * (180 + 40 * math.sin(t * 3)) * t) * (0.6 + 0.4 * math.sin(t * 9))
            frames += struct.pack('<h', int(v * 32767))
        w.writeframes(bytes(frames))


def get_xtts():
    if _tts['obj'] is None:
        os.environ.setdefault('COQUI_TOS_AGREED', '1')
        os.environ['TTS_HOME'] = str(DATA / 'models')
        from TTS.api import TTS
        dev = device()
        log('Loading XTTS v2 on', dev)
        _tts['obj'] = TTS('tts_models/multilingual/multi-dataset/xtts_v2').to(dev)
        _tts['device'] = dev
    return _tts['obj']


def join_wavs(parts, out, gap=0.18):
    with wave.open(str(parts[0])) as w0:
        params = w0.getparams()
    sil = b'\x00\x00' * int(params.framerate * gap)
    with wave.open(str(out), 'wb') as wo:
        wo.setparams(params)
        for i, p in enumerate(parts):
            with wave.open(str(p)) as w:
                wo.writeframes(w.readframes(w.getnframes()))
            if i < len(parts) - 1:
                wo.writeframes(sil)


def outputs_dir():
    d = DATA / 'out'
    d.mkdir(parents=True, exist_ok=True)
    return d


def index_path():
    return outputs_dir() / 'index.json'


def load_index():
    try:
        return json.loads(index_path().read_text('utf-8'))
    except Exception:
        return []


def save_index(ix):
    index_path().write_text(json.dumps(ix), 'utf-8')


def speak_job(job, req):
    text = (req.get('text') or '').strip()
    voice = req.get('voice') or {}
    fmt = 'wav' if req.get('format') == 'wav' else 'mp3'
    speed = max(0.6, min(1.6, float(req.get('speed') or 1.0)))
    lang = req.get('lang') or 'en'
    tmp = DATA / 'tmp' / job['id']
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        oid = uuid.uuid4().hex[:10]
        final_wav = tmp / 'out.wav'
        final_mp3 = tmp / 'out.mp3'
        label = ''
        if voice.get('kind') == 'clone':
            ref = voices_dir() / voice['id'] / 'ref.wav'
            if not ref.exists():
                raise RuntimeError('That cloned voice no longer exists.')
            meta = json.loads((voices_dir() / voice['id'] / 'meta.json').read_text('utf-8'))
            label = meta['name']
            chunks = split_text(text)
            parts = []
            with GEN_LOCK:
                if FAKE:
                    tts = None
                else:
                    job['msg'] = 'Loading the voice model (first time takes a while)'
                    tts = get_xtts()
                for i, ch in enumerate(chunks):
                    job['msg'] = 'Speaking part %d of %d' % (i + 1, len(chunks))
                    p = tmp / ('p%03d.wav' % i)
                    if FAKE:
                        fake_wave(p, ch, speed)
                    else:
                        tts.tts_to_file(text=ch, speaker_wav=str(ref), language=lang, file_path=str(p), speed=speed, split_sentences=False)
                    parts.append(p)
                    job['progress'] = (i + 1) / len(chunks)
            join_wavs(parts, final_wav)
            src, srcfmt = final_wav, 'wav'
        else:
            vid = voice.get('id') or ''
            label = vid
            job['msg'] = 'Generating speech'
            job['progress'] = 0.1
            if FAKE:
                fake_wave(final_wav, text, speed)
                src, srcfmt = final_wav, 'wav'
            else:
                import edge_tts
                rate = '%+d%%' % round((speed - 1) * 100)
                pitch = '%+dHz' % int(req.get('pitch') or 0)
                asyncio.run(edge_tts.Communicate(text, vid, rate=rate, pitch=pitch).save(str(final_mp3)))
                src, srcfmt = final_mp3, 'mp3'
            for v in edge_voice_list():
                if v['id'] == vid:
                    label = '%s (%s)' % (v['name'], v['lang'])
        name = '%s.%s' % (oid, fmt)
        dest = outputs_dir() / name
        if srcfmt == fmt:
            shutil.move(str(src), str(dest))
        else:
            run_ffmpeg(['-i', str(src), '-q:a', '2', str(dest)] if fmt == 'mp3' else ['-i', str(src), str(dest)])
        ix = load_index()
        ix.insert(0, {'file': name, 'voice': label, 'text': text[:140], 'created': int(time.time()), 'kind': voice.get('kind')})
        save_index(ix[:200])
        finish(job, state='done', progress=1.0, msg='Done', result={'file': name})
    except Exception as e:
        log('speak failed:', repr(e))
        finish(job, state='error', error=str(e) or e.__class__.__name__)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def install_job(job):
    def say(s):
        job['log'] = (job['log'] + [s])[-40:]
        job['msg'] = s
    try:
        if FAKE:
            for i in range(5):
                say('Installing (demo) step %d of 5' % (i + 1)); job['progress'] = (i + 1) / 5; time.sleep(.3)
            finish(job, state='done', progress=1.0, msg='Voice cloning is ready (demo)')
            return
        vi = sys.version_info
        if vi < (3, 11):
            raise RuntimeError('Voice cloning needs Python 3.11 or newer. You have %d.%d. Install Python 3.12 from python.org and start Voxa again.' % vi[:2])
        say('Installing the cloning engine. This downloads a few hundred MB.')
        job['progress'] = 0.05
        ok = False
        for spec in ('coqui-tts[cpu,codec]', 'coqui-tts[cpu]', 'coqui-tts torch torchaudio'):
            cmd = [sys.executable, '-m', 'pip', 'install', '--upgrade'] + spec.split(' ')
            say('pip install ' + spec)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                line = line.strip()
                if line:
                    say(line[:160])
            if p.wait() == 0:
                ok = True
                break
        if not ok:
            raise RuntimeError('The cloning engine could not be installed. See the log above.')
        job['progress'] = 0.5
        say('Downloading the voice model (about 1.8 GB). Please wait.')
        sub = subprocess.run([sys.executable, '-c', 'import os;os.environ["COQUI_TOS_AGREED"]="1";os.environ["TTS_HOME"]=r"%s";from TTS.api import TTS;TTS("tts_models/multilingual/multi-dataset/xtts_v2")' % (DATA / 'models')], capture_output=True, text=True)
        if sub.returncode:
            raise RuntimeError('Model download failed: ' + sub.stderr.strip()[-300:])
        finish(job, state='done', progress=1.0, msg='Voice cloning is ready')
    except Exception as e:
        finish(job, state='error', error=str(e))


# ---------------- http ----------------
def status():
    clone_ready = FAKE or have('TTS')
    return {'fake': FAKE, 'device': device() if have('torch') else 'cpu', 'ffmpeg': bool(ffmpeg_path()), 'clone_engine': clone_ready,
            'stock_engine': FAKE or have('edge_tts'), 'python': '%d.%d' % sys.version_info[:2], 'langs': XTTS_LANGS,
            'model_cached': FAKE or (DATA / 'models').exists()}


class H(BaseHTTPRequestHandler):
    server_version = 'Voxa'

    def log_message(self, *a):
        pass

    def _ok_host(self):
        host = (self.headers.get('Host') or '').split(':')[0]
        if self.server.lan:
            return True
        return host in ('127.0.0.1', 'localhost')

    def _auth(self):
        q = parse_qs(urlparse(self.path).query)
        t = self.headers.get('X-Token') or (q.get('t') or [''])[0]
        return hmac.compare_digest(t, TOKEN)

    def _send(self, code, body, ctype='application/json', extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype, download=None):
        if not path.exists():
            return self._send(404, {'error': 'not found'})
        size = path.stat().st_size
        rng = self.headers.get('Range')
        start, end, code = 0, size - 1, 200
        if rng and rng.startswith('bytes='):
            a, _, b = rng[6:].partition('-')
            try:
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                code = 206
            except ValueError:
                pass
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if code == 206:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        if download:
            self.send_header('Content-Disposition', 'attachment; filename="%s"' % download)
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                b = f.read(min(65536, left))
                if not b:
                    break
                self.wfile.write(b)
                left -= len(b)

    def _json_body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n > 2_000_000:
            raise ValueError('too large')
        return json.loads(self.rfile.read(n) or b'{}')

    def do_GET(self):
        try:
            if not self._ok_host():
                return self._send(403, {'error': 'bad host'})
            u = urlparse(self.path)
            p = u.path
            if p == '/':
                if not self._auth():
                    return self._send(403, 'Open the full address printed in the Voxa window (it includes ?t=...).', 'text/plain')
                return self._send(200, (HERE / 'ui.html').read_text('utf-8'), 'text/html; charset=utf-8')
            if not self._auth():
                return self._send(403, {'error': 'forbidden'})
            if p == '/api/status':
                return self._send(200, status())
            if p == '/api/voices':
                return self._send(200, {'clones': list_clones(), 'stock': edge_voice_list()})
            if p == '/api/out':
                return self._send(200, load_index())
            if p.startswith('/api/job/'):
                j = JOBS.get(p.rsplit('/', 1)[-1])
                return self._send(200 if j else 404, j or {'error': 'unknown job'})
            if p.startswith('/file/out/'):
                name = Path(unquote(p.rsplit('/', 1)[-1])).name
                ct = 'audio/mpeg' if name.endswith('.mp3') else 'audio/wav'
                dl = 'voxa-' + name if parse_qs(u.query).get('dl') else None
                return self._file(outputs_dir() / name, ct, dl)
            if p.startswith('/file/voice/'):
                vid = Path(p.rsplit('/', 1)[-1]).name
                return self._file(voices_dir() / vid / 'ref.wav', 'audio/wav')
            return self._send(404, {'error': 'not found'})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._send(500, {'error': str(e)})

    def do_POST(self):
        try:
            if not self._ok_host() or not self._auth():
                return self._send(403, {'error': 'forbidden'})
            u = urlparse(self.path)
            p = u.path
            if p == '/api/clone':
                q = parse_qs(u.query)
                if (q.get('consent') or [''])[0] != '1':
                    return self._send(400, {'error': 'Please confirm you have the right to clone this voice.'})
                n = int(self.headers.get('Content-Length') or 0)
                if n <= 0 or n > MAX_UPLOAD:
                    return self._send(400, {'error': 'The audio file is empty or larger than 200 MB.'})
                raw = DATA / 'tmp' / (uuid.uuid4().hex + '.bin')
                raw.parent.mkdir(parents=True, exist_ok=True)
                with open(raw, 'wb') as f:
                    left = n
                    while left > 0:
                        b = self.rfile.read(min(1 << 20, left))
                        if not b:
                            break
                        f.write(b)
                        left -= len(b)
                try:
                    meta = make_clone(slug((q.get('name') or ['Voice'])[0]), raw)
                except Exception as e:
                    return self._send(400, {'error': 'Could not read that audio: %s' % e})
                finally:
                    raw.unlink(missing_ok=True)
                return self._send(200, meta)
            body = self._json_body()
            if p == '/api/speak':
                text = (body.get('text') or '').strip()
                if not text:
                    return self._send(400, {'error': 'Type some text first.'})
                if len(text) > 20000:
                    return self._send(400, {'error': 'Text is limited to 20,000 characters per request.'})
                v = body.get('voice') or {}
                if v.get('kind') == 'clone' and not (FAKE or have('TTS')):
                    return self._send(400, {'error': 'Install the voice cloning engine first (Clone tab).'})
                if v.get('kind') != 'clone' and not (FAKE or have('edge_tts')):
                    return self._send(400, {'error': 'The stock voice package is missing. Run Start Voxa again.'})
                job = new_job('speak')
                threading.Thread(target=speak_job, args=(job, body), daemon=True).start()
                return self._send(200, {'job': job['id']})
            if p == '/api/install':
                job = new_job('install')
                threading.Thread(target=install_job, args=(job,), daemon=True).start()
                return self._send(200, {'job': job['id']})
            if p == '/api/voice/delete':
                vid = Path(str(body.get('id', ''))).name
                shutil.rmtree(voices_dir() / vid, ignore_errors=True)
                return self._send(200, {'ok': True})
            if p == '/api/voice/rename':
                vid = Path(str(body.get('id', ''))).name
                m = voices_dir() / vid / 'meta.json'
                if m.exists():
                    meta = json.loads(m.read_text('utf-8'))
                    meta['name'] = slug(str(body.get('name', '')))
                    m.write_text(json.dumps(meta), 'utf-8')
                return self._send(200, {'ok': True})
            if p == '/api/out/delete':
                name = Path(str(body.get('file', ''))).name
                (outputs_dir() / name).unlink(missing_ok=True)
                save_index([x for x in load_index() if x['file'] != name])
                return self._send(200, {'ok': True})
            return self._send(404, {'error': 'not found'})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            self._send(500, {'error': str(e)})


class Srv(ThreadingHTTPServer):
    daemon_threads = True
    lan = False


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        return s.getsockname()[0]
    except Exception:
        return '127.0.0.1'
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8787)
    ap.add_argument('--lan', action='store_true', help='let phones on the same Wi-Fi open Voxa')
    ap.add_argument('--no-browser', action='store_true')
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    shutil.rmtree(DATA / 'tmp', ignore_errors=True)
    srv = Srv(('0.0.0.0' if a.lan else '127.0.0.1', a.port), H)
    srv.lan = a.lan
    url = 'http://127.0.0.1:%d/?t=%s' % (a.port, TOKEN)
    log('\n  Voxa is running. Keep this window open.\n')
    log('  On this computer:  ' + url)
    if a.lan:
        log('  On your phone (same Wi-Fi):  http://%s:%d/?t=%s' % (lan_ip(), a.port, TOKEN))
        log('  Anyone with this address can use Voxa while it runs. Do not share it.')
    log('')
    if not a.no_browser:
        threading.Timer(.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
