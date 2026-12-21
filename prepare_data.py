import gzip, sqlite3, argparse
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
a = p.parse_args()
out = Path("data/real_estate.sqlite")
out.parent.mkdir(exist_ok=True)
if out.exists():
    raise SystemExit("Database already exists; remove manually only if intended")
with sqlite3.connect(out) as c:
    c.executescript(gzip.open(a.source, "rt", encoding="utf-8").read())
    assert c.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert not c.execute("PRAGMA foreign_key_check").fetchall()
    assert c.execute("SELECT count(*) FROM transactions").fetchone() == (1000,)
print(out)
