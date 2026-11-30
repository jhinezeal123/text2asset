"""Fast GCP-to-Google-Drive checkpoint backup and restore for Colab runtimes."""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

import google.auth
from google.auth.transport.requests import AuthorizedSession, Request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_job as cj  # noqa: E402

QUOTA_PROJECT = "text2asset-colab-701934"
FOLDER_NAME = "text2asset_sft_v2_ckpt"
SCOPES = ["https://www.googleapis.com/auth/drive.file"]
STEP_RE = re.compile(r"checkpoint-(\d+)\.tar$")


def get_creds():
    creds, _ = google.auth.default(scopes=SCOPES, quota_project_id=QUOTA_PROJECT)
    creds.refresh(Request())
    return AuthorizedSession(creds), creds.token


def ensure_folder(sess: AuthorizedSession, name: str) -> str:
    q = f"name='{name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    r = sess.get(
        "https://www.googleapis.com/drive/v3/files",
        params={"q": q, "fields": "files(id,name)", "pageSize": 10},
        timeout=30,
    )
    r.raise_for_status()
    files = r.json().get("files", [])
    if files:
        return files[0]["id"]
    r2 = sess.post(
        "https://www.googleapis.com/drive/v3/files",
        params={"fields": "id,name"},
        json={"name": name, "mimeType": "application/vnd.google-apps.folder"},
        timeout=30,
    )
    r2.raise_for_status()
    return r2.json()["id"]


def list_ckpts(sess: AuthorizedSession, folder_id: str) -> list[dict]:
    q = f"'{folder_id}' in parents and trashed=false"
    r = sess.get(
        "https://www.googleapis.com/drive/v3/files",
        params={"q": q, "fields": "files(id,name,size,modifiedTime)", "pageSize": 100},
        timeout=30,
    )
    r.raise_for_status()
    items = []
    for f in r.json().get("files", []):
        m = STEP_RE.match(f.get("name", ""))
        if m:
            f["step"] = int(m.group(1))
            items.append(f)
    items.sort(key=lambda x: x["step"])
    return items


def cmd_push(rt: cj.Runtime, a) -> int:
    sess, token = get_creds()
    folder_id = ensure_folder(sess, a.folder)
    existing = list_ckpts(sess, folder_id)
    drive_max_step = existing[-1]["step"] if existing else -1

    probe_out = rt.run(
        f"""
import glob, json, os, re, time
cks = sorted(
    glob.glob(os.path.join({cj.REMOTE!r}, {a.src!r}, 'checkpoint-*')),
    key=lambda p: int(re.sub(r'\\D', '', os.path.basename(p)) or 0),
)
def is_ready(p):
    if os.path.exists(os.path.join(p, '.ready')):
        return True
    ts = os.path.join(p, 'trainer_state.json')
    has_adapter = os.path.exists(os.path.join(p, 'adapter_model.safetensors')) or os.path.exists(os.path.join(p, 'adapter_model.bin'))
    if not (os.path.exists(ts) and has_adapter):
        return False
    try:
        json.load(open(ts, encoding='utf-8'))
    except Exception:
        return False
    now = time.time()
    mtimes = [os.path.getmtime(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs]
    return bool(mtimes) and (now - max(mtimes) >= 15)

ready = [p for p in cks if is_ready(p)]
if not ready:
    print(json.dumps({{'status': 'none'}}))
else:
    ck = ready[-1]
    name = os.path.basename(ck)
    step = int(re.sub(r'\\D', '', name) or 0)
    if step <= {drive_max_step}:
        print(json.dumps({{'status': 'skip', 'name': name, 'step': step}}))
    else:
        print(json.dumps({{'status': 'ready', 'name': name, 'step': step}}))
""",
        timeout=120,
    ).strip()
    info = json.loads(probe_out.splitlines()[-1])
    if info["status"] == "none":
        print("GDRIVE_NONE")
        return 0
    if info["status"] == "skip":
        print(f"GDRIVE_SKIP drive already has checkpoint-{drive_max_step} (>= {info['name']})")
        return 0

    name = info["name"]
    res = _upload_remote_dir(rt, sess, token, folder_id, f"{a.src.rstrip('/')}/{name}", f"{name}.tar", name)
    file_id, total = res["file_id"], int(res["size"])

    updated = list_ckpts(sess, folder_id)
    keep = max(1, int(a.keep))
    to_del = updated[:-keep] if len(updated) > keep else []
    for old in to_del:
        try:
            sess.delete(f"https://www.googleapis.com/drive/v3/files/{old['id']}", timeout=30)
        except Exception:
            pass

    print(f"GDRIVE_PUSHED {name} {total / 1e6:.0f} MB in {res['elapsed']}s (id={file_id})")
    return 0


def _upload_remote_dir(
    rt: cj.Runtime,
    sess: AuthorizedSession,
    token: str,
    folder_id: str,
    src_rel: str,
    drive_filename: str,
    arcname: str,
) -> dict:
    """Snapshot, tar, and stream any remote /content/t2a/<src_rel> directory directly to Google Drive."""
    r_init = sess.post(
        "https://www.googleapis.com/upload/drive/v3/files",
        params={"uploadType": "resumable", "fields": "id,name,size"},
        json={"name": drive_filename, "parents": [folder_id]},
        headers={"X-Upload-Content-Type": "application/x-tar"},
        timeout=30,
    )
    r_init.raise_for_status()
    upload_url = r_init.headers["Location"]

    tag = uuid.uuid4().hex[:8]
    up_out = rt.run(
        f"""
import json, os, requests, shutil, tarfile, time

t0 = time.time()
ck = os.path.join({cj.REMOTE!r}, {src_rel!r})
assert os.path.isdir(ck), f'missing remote dir: {{ck}}'
snap = os.path.join({cj.REMOTE!r}, '.snap_{tag}')
tar_path = '/tmp/t2a_gd_{tag}.tar'
token = {token!r}
upload_url = {upload_url!r}
quota_proj = {QUOTA_PROJECT!r}

shutil.rmtree(snap, ignore_errors=True)
if os.path.exists(tar_path):
    os.remove(tar_path)

file_meta = None
total = 0
try:
    try:
        shutil.copytree(ck, snap, copy_function=os.link)
    except OSError:
        shutil.rmtree(snap, ignore_errors=True)
        shutil.copytree(ck, snap)
    try:
        with tarfile.open(tar_path, 'w') as tf:
            tf.add(snap, arcname={arcname!r})
    finally:
        shutil.rmtree(snap, ignore_errors=True)

    total = os.path.getsize(tar_path)
    chunk_sz = 64 << 20
    with open(tar_path, 'rb') as f:
        start = 0
        while start < total:
            data = f.read(chunk_sz)
            if not data:
                break
            end = start + len(data) - 1
            headers = {{
                'Authorization': f'Bearer {{token}}',
                'X-Goog-User-Project': quota_proj,
                'Content-Type': 'application/x-tar',
                'Content-Range': f'bytes {{start}}-{{end}}/{{total}}',
            }}
            last_err = None
            resp = None
            for attempt in range(3):
                try:
                    resp = requests.put(upload_url, data=data, headers=headers, timeout=180)
                    if resp.status_code in (200, 201, 308):
                        break
                    last_err = f'HTTP {{resp.status_code}}: {{resp.text[:200]}}'
                except Exception as ex:
                    last_err = f'{{type(ex).__name__}}: {{str(ex)[:200]}}'
                if attempt < 2:
                    time.sleep(5)
            else:
                raise RuntimeError(f'chunk {{start}}-{{end}} failed: {{last_err}}')
            if resp.status_code in (200, 201):
                file_meta = resp.json()
            start = end + 1

    if not file_meta or 'id' not in file_meta:
        raise RuntimeError('Upload finished without file id')
    print(json.dumps({{'name': {drive_filename!r}, 'file_id': file_meta['id'], 'size': total, 'elapsed': round(time.time() - t0, 1)}}))
finally:
    shutil.rmtree(snap, ignore_errors=True)
    if os.path.exists(tar_path):
        os.remove(tar_path)
""",
        timeout=600,
    ).strip()

    res = json.loads(up_out.splitlines()[-1])
    file_id = res["file_id"]
    total = int(res["size"])

    r_ver = sess.get(
        f"https://www.googleapis.com/drive/v3/files/{file_id}",
        params={"fields": "id,name,size"},
        timeout=30,
    )
    r_ver.raise_for_status()
    v = r_ver.json()
    remote_sz = int(v.get("size", -1))
    if remote_sz != total:
        raise RuntimeError(f"GDRIVE_ERR size mismatch for {file_id}: {remote_sz} != {total}")
    return res


def cmd_push_dir(rt: cj.Runtime, a) -> int:
    """Tar and upload an arbitrary remote /content/t2a/<src> directory to Drive as <name>.tar."""
    sess, token = get_creds()
    folder_id = ensure_folder(sess, a.folder)
    arcname = a.name or Path(a.src.rstrip("/")).name
    tar_name = arcname if arcname.endswith(".tar") else f"{arcname}.tar"
    res = _upload_remote_dir(rt, sess, token, folder_id, a.src, tar_name, arcname)
    print(f"GDRIVE_PUSHED_DIR {tar_name} {int(res['size']) / 1e6:.1f} MB in {res['elapsed']}s (id={res['file_id']})")
    return 0


def cmd_restore(rt: cj.Runtime, a) -> int:
    sess, token = get_creds()
    folder_id = ensure_folder(sess, a.folder)
    items = list_ckpts(sess, folder_id)
    if not items:
        raise SystemExit("GDRIVE_RESTORE_ERR no checkpoint-*.tar in Drive folder")
    target = items[-1]
    file_id = target["id"]
    tar_name = target["name"]
    ckpt_name = tar_name[:-4]
    expected_size = int(target["size"])
    tag = uuid.uuid4().hex[:8]

    out = rt.run(
        f"""
import json, os, requests, shutil, tarfile

dst_root = os.path.join({cj.REMOTE!r}, {a.dst!r})
tar_path = '/tmp/t2a_gd_restore_{tag}.tar'
token = {token!r}
file_id = {file_id!r}
quota_proj = {QUOTA_PROJECT!r}
expected = {expected_size}

try:
    with requests.get(
        f'https://www.googleapis.com/drive/v3/files/{{file_id}}',
        params={{'alt': 'media'}},
        headers={{'Authorization': f'Bearer {{token}}', 'X-Goog-User-Project': quota_proj}},
        stream=True,
        timeout=180,
    ) as r:
        r.raise_for_status()
        with open(tar_path, 'wb') as f:
            for ch in r.iter_content(chunk_size=16 << 20):
                if ch:
                    f.write(ch)

    got = os.path.getsize(tar_path)
    assert got == expected, f'size mismatch {{got}} != {{expected}}'
    shutil.rmtree(dst_root, ignore_errors=True)
    os.makedirs(dst_root, exist_ok=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(dst_root, filter='data')

    ck_dir = os.path.join(dst_root, {ckpt_name!r})
    ts_path = os.path.join(ck_dir, 'trainer_state.json')
    has_adapter = os.path.exists(os.path.join(ck_dir, 'adapter_model.safetensors')) or os.path.exists(os.path.join(ck_dir, 'adapter_model.bin'))
    assert os.path.exists(ts_path) and has_adapter, f'missing checkpoint files in {{ck_dir}}'
    json.load(open(ts_path, encoding='utf-8'))
    print('GDRIVE_RESTORED', {ckpt_name!r})
finally:
    if os.path.exists(tar_path):
        os.remove(tar_path)
""",
        timeout=600,
    ).strip()
    print(out)
    return 0 if f"GDRIVE_RESTORED {ckpt_name}" in out else 1


def cmd_status(a) -> int:
    sess, _ = get_creds()
    folder_id = ensure_folder(sess, a.folder)
    items = list_ckpts(sess, folder_id)
    if not items:
        print(f"GDRIVE_EMPTY folder={a.folder} (id={folder_id})")
        return 0
    print(f"GDRIVE_FOLDER {a.folder} (id={folder_id}):")
    for f in items:
        sz_mb = int(f.get("size", 0)) / 1e6
        print(f"  {f['name']} | {sz_mb:.1f} MB | {f.get('modifiedTime')} | id={f['id']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["push", "push-dir", "restore", "status"])
    ap.add_argument("--runtime", default="t2a-sft-v2")
    ap.add_argument("--src", default="results/sft_gpu/ckpt")
    ap.add_argument("--dst", default="resume")
    ap.add_argument("--name", default="")
    ap.add_argument("--folder", default=FOLDER_NAME)
    ap.add_argument("--keep", type=int, default=1)
    a = ap.parse_args()

    if a.cmd == "status":
        return cmd_status(a)
    rt = cj.Runtime(a.runtime)
    if a.cmd == "push":
        return cmd_push(rt, a)
    if a.cmd == "push-dir":
        return cmd_push_dir(rt, a)
    if a.cmd == "restore":
        return cmd_restore(rt, a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
