"""Questions about the Chinook music store, each with one exact answer computed by its gold SQL.

The agent never sees the SQL: it gets the question and the MCP server's tools and has to find the tables itself.
Train and test differ two ways: 3 question types appear only in test (does it generalise past the phrasings it
trained on?), and 20% of albums, artists and customers are held out of train (did it learn to look things up, or
memorise the answers?).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import sys
import urllib.request
from pathlib import Path

DB_URL = "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite"
DB_SHA256 = "bdf635be69850bd3be09c9a2dbeef7ddfb80036bd3ef3381383cd03b61e4a61a"

# (id, question template, gold SQL returning one row and one column, SQL listing the parameters, split)
TEMPLATES = [
    ("album_tracks", "How many tracks are on the album '{0}'?",
     "SELECT count(*) FROM Track t JOIN Album a USING (AlbumId) WHERE a.Title = ?",
     "SELECT Title FROM Album", "both"),
    ("album_artist", "Which artist released the album '{0}'?",
     "SELECT ar.Name FROM Album a JOIN Artist ar USING (ArtistId) WHERE a.Title = ?",
     "SELECT Title FROM Album", "both"),
    ("artist_albums", "How many albums by {0} does the store have?",
     "SELECT count(*) FROM Album a JOIN Artist ar USING (ArtistId) WHERE ar.Name = ?",
     "SELECT Name FROM Artist WHERE ArtistId IN (SELECT ArtistId FROM Album)", "both"),
    ("track_genre", "What genre is the track '{0}'?",
     "SELECT g.Name FROM Track t JOIN Genre g USING (GenreId) WHERE t.Name = ?",
     "SELECT Name FROM Track GROUP BY Name HAVING count(*) = 1", "both"),
    ("album_minutes", "How long is the album '{0}' in whole minutes, rounded down?",
     "SELECT sum(t.Milliseconds) / 60000 FROM Track t JOIN Album a USING (AlbumId) WHERE a.Title = ?",
     "SELECT Title FROM Album", "both"),
    ("country_customers", "How many customers live in {0}?",
     "SELECT count(*) FROM Customer WHERE Country = ?",
     "SELECT DISTINCT Country FROM Customer", "both"),
    ("country_year_sales", "What were total sales to customers billed in {0} in {1}, in dollars?",
     "SELECT round(sum(Total), 2) FROM Invoice WHERE BillingCountry = ? AND strftime('%Y', InvoiceDate) = ?",
     "SELECT DISTINCT BillingCountry, strftime('%Y', InvoiceDate) FROM Invoice", "both"),
    ("customer_rep", "Who is the support rep for the customer {0} {1}? Give their full name.",
     "SELECT e.FirstName || ' ' || e.LastName FROM Customer c JOIN Employee e ON e.EmployeeId = c.SupportRepId "
     "WHERE c.FirstName = ? AND c.LastName = ?",
     "SELECT FirstName, LastName FROM Customer", "both"),
    ("playlist_genre_tracks", "How many {1} tracks are in the playlist '{0}'?",
     "SELECT count(*) FROM PlaylistTrack pt JOIN Playlist p USING (PlaylistId) JOIN Track t USING (TrackId) "
     "JOIN Genre g USING (GenreId) WHERE p.Name = ? AND g.Name = ?",
     "SELECT DISTINCT p.Name, g.Name FROM PlaylistTrack pt JOIN Playlist p USING (PlaylistId) JOIN Track t USING (TrackId) "
     "JOIN Genre g USING (GenreId) WHERE p.Name IN (SELECT Name FROM Playlist GROUP BY Name HAVING count(*) = 1)", "both"),
    ("artist_top_track", "Which track by {0} has sold the most copies?",
     "SELECT t.Name FROM InvoiceLine il JOIN Track t USING (TrackId) JOIN Album a USING (AlbumId) JOIN Artist ar USING (ArtistId) "
     "WHERE ar.Name = ? GROUP BY t.TrackId ORDER BY sum(il.Quantity) DESC LIMIT 1",
     "SELECT Name FROM Artist WHERE ArtistId IN (SELECT ArtistId FROM Album)", "both"),
    ("customer_year_invoices", "How many invoices did {0} {1} receive in {2}?",
     "SELECT count(*) FROM Invoice i JOIN Customer c USING (CustomerId) WHERE c.FirstName = ? AND c.LastName = ? "
     "AND strftime('%Y', i.InvoiceDate) = ?",
     "SELECT c.FirstName, c.LastName, y FROM Customer c, (SELECT DISTINCT strftime('%Y', InvoiceDate) y FROM Invoice)", "both"),
    ("employee_manager", "Who does {0} {1} report to? Give their full name.",
     "SELECT m.FirstName || ' ' || m.LastName FROM Employee e JOIN Employee m ON m.EmployeeId = e.ReportsTo "
     "WHERE e.FirstName = ? AND e.LastName = ?",
     "SELECT FirstName, LastName FROM Employee WHERE ReportsTo IS NOT NULL", "both"),
    # test only: phrasings and joins the agent never trained on
    ("country_top_customer", "Which customer in {0} has spent the most in total? Give their full name.",
     "SELECT c.FirstName || ' ' || c.LastName FROM Invoice i JOIN Customer c USING (CustomerId) WHERE c.Country = ? "
     "GROUP BY c.CustomerId ORDER BY sum(i.Total) DESC LIMIT 1",
     "SELECT DISTINCT Country FROM Customer", "test"),
    ("playlist_artists", "How many different artists have tracks in the playlist '{0}'?",
     "SELECT count(DISTINCT a.ArtistId) FROM PlaylistTrack pt JOIN Playlist p USING (PlaylistId) JOIN Track t USING (TrackId) "
     "JOIN Album a USING (AlbumId) WHERE p.Name = ?",
     "SELECT Name FROM Playlist GROUP BY Name HAVING count(*) = 1", "test"),
    ("album_top_genre", "Which genre has the most tracks on the album '{0}'?",
     "SELECT g.Name FROM Track t JOIN Album a USING (AlbumId) JOIN Genre g USING (GenreId) WHERE a.Title = ? "
     "GROUP BY g.GenreId ORDER BY count(*) DESC LIMIT 1",
     "SELECT Title FROM Album WHERE AlbumId IN (SELECT AlbumId FROM Track GROUP BY AlbumId HAVING count(DISTINCT GenreId) > 1)", "test"),
]

def ensure_db(path: str) -> str:
    """Download Chinook to `path` once, check it, and make it read-only, so a write query fails instead of changing
    the data under other rollouts."""
    if not os.path.exists(path):
        tmp = path + ".part"
        urllib.request.urlretrieve(DB_URL, tmp)
        got = hashlib.sha256(Path(tmp).read_bytes()).hexdigest()
        if got != DB_SHA256:
            os.remove(tmp)
            raise RuntimeError(f"{DB_URL} has SHA-256 {got}, expected {DB_SHA256}")
        os.chmod(tmp, 0o444)
        os.replace(tmp, path)
    return path



HELD_OUT = 0.2  # share of albums, artists and customers kept out of train
CAP = {"train": 300, "test": 40}  # per question type, so no one type (track genre has 3,000) swamps the set
# One-join lookups the base 2B already answers in plain text (track genre 92%, album artist 80% on a probe of the
# held-out set): kept, but few, so the set measures the multi-step questions (sums, "the most", two filters).
LOOKUPS = {"track_genre", "album_artist", "album_tracks", "artist_albums", "country_customers", "customer_rep",
           "employee_manager"}
LOOKUP_CAP = {"train": 40, "test": 4}


def unique_answer(db, sql, params):
    """The one answer, or None when the question has no answer or more than one (a tie for 'the most')."""
    if "LIMIT 1" in sql:  # 'the most': select the ordering score too, and drop the question if the top two tie
        order = sql.split("ORDER BY ")[1].split(" DESC")[0]
        top = db.execute(sql.replace("LIMIT 1", "LIMIT 2").replace("SELECT ", f"SELECT {order}, ", 1), params).fetchall()
        if not top or len(top) == 2 and top[0][0] == top[1][0]:
            return None
        v = top[0][1]
    else:
        rows = db.execute(sql, params).fetchall()
        if len(rows) != 1:
            return None
        v = rows[0][0]
    if v is None:
        return None
    return round(v, 2) if isinstance(v, float) else v


def held(name: str) -> bool:
    """Stable 20% hold-out by name, so train and test never share an album, artist or customer."""
    return (hash_name(name) % 100) < HELD_OUT * 100


def hash_name(s: str) -> int:
    import hashlib
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def build(db_path: str, seed: int = 0) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    out = {"train": [], "test": []}
    for tid, q, sql, params_sql, split in TEMPLATES:
        for p in db.execute(params_sql).fetchall():
            ans = unique_answer(db, sql, p)
            if ans is None:
                continue
            key = " ".join(str(x) for x in p[:2])
            dest = "test" if split == "test" or held(key) else "train"
            out[dest].append({"question": q.format(*p), "answer": json.dumps(ans), "template": tid,
                              "info": {"sql": sql, "params": list(p)}})
    rng = random.Random(seed)
    for k in out:
        rng.shuffle(out[k])
        kept, n = [], {}
        for r in out[k]:
            n[r["template"]] = n.get(r["template"], 0) + 1
            if n[r["template"]] <= (LOOKUP_CAP if r["template"] in LOOKUPS else CAP)[k]:
                kept.append(r)
        out[k] = kept
    return out


if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else ensure_db(str(Path(__file__).with_name("chinook.sqlite")))
    sets = build(db)
    from collections import Counter
    for k, rows in sets.items():
        print(k, len(rows), dict(Counter(r["template"] for r in rows)))
    # checks: no entity shared between train and test for the hold-out templates, and every gold re-derives
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    for r in sets["test"][:50] + sets["train"][:50]:
        assert json.dumps(unique_answer(con, r["info"]["sql"], tuple(r["info"]["params"]))) == r["answer"], r
    train_keys = {" ".join(map(str, r["info"]["params"][:2])) for r in sets["train"]}
    leak = [r for r in sets["test"] if r["template"] in {t[0] for t in TEMPLATES if t[4] == "both"}
            and " ".join(map(str, r["info"]["params"][:2])) in train_keys]
    assert not leak, leak[:3]
    for r in sets["train"][:3] + sets["test"][:3]:
        print(r["template"], "|", r["question"], "->", r["answer"])
