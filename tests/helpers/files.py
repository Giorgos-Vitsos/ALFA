# small files and archives that many tests write
import io
import zipfile

NOTES = "Σημειώσεις του μαθήματος για την εξέταση."
CODE = "def main():\n    print('γεια')\n"


def as_bytes(data):
    return data.encode("utf-8") if isinstance(data, str) else data


# a folder with {relative path: text or bytes}
def write(root, files):
    for name, data in files.items():
        f = root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(as_bytes(data))
    return root


# the bytes of a zip with {name: text or bytes}
def zip_bytes(files, method=zipfile.ZIP_DEFLATED):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", method) as z:
        for name, data in files.items():
            z.writestr(name, as_bytes(data))
    return buffer.getvalue()
