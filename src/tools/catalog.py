"""Music catalog tools."""

import json
import unicodedata

from langchain_core.tools import tool
from rapidfuzz import fuzz, process, utils

from src.db.database import execute_query
from src.resilience import handle_unavailable
from src.tools.responses import invalid_input, not_found, parse_id

# Minimum token_sort_ratio score (0-100) for a fuzzy match.
FUZZY_SCORE_CUTOFF = 75
# Words too common to identify an artist, skipped by the word-by-word match.
COMMON_WORDS = frozenset({"the", "and", "of", "a", "an", "feat", "with"})
# Shorter queries are too close to too many unrelated words.
MIN_WORD_MATCH_LENGTH = 4
MAX_SONG_RESULTS = 10
MAX_ARTIST_TRACKS = 20
MAX_GENRE_TRACKS = 10


def _normalize(name: str) -> str:
    """Lowercase, and strip accents and punctuation, ready for comparison."""
    decomposed = unicodedata.normalize("NFKD", name)
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    return utils.default_process(without_accents)


def _match_by_word(wanted: str, names: dict[int, str]) -> set[int]:
    """Return the ids of artists with a single word that is close to `wanted`.

    This catches a misspelled part of a name, such as "zepplin".
    """
    if len(wanted) < MIN_WORD_MATCH_LENGTH or wanted in COMMON_WORDS:
        return set()

    return {
        artist_id
        for artist_id, name in names.items()
        if any(
            fuzz.token_sort_ratio(wanted, word) >= FUZZY_SCORE_CUTOFF
            for word in name.split()
            if word not in COMMON_WORDS
        )
    }


def _ids_containing(sql: str, query: str) -> set[int]:
    """Run `sql`, which selects an `id` column using LIKE :pattern ESCAPE '\\'."""
    # % and _ are LIKE wildcards, so escape any the user typed.
    escaped = query.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
    rows = json.loads(execute_query(sql, {"pattern": f"%{escaped}%"}))
    return {row["id"] for row in rows}


def _fuzzy_ids(wanted: str, names: dict[int, str]) -> set[int]:
    """Return the ids of names that score at least FUZZY_SCORE_CUTOFF."""
    matches = process.extract(
        wanted,
        names,
        scorer=fuzz.token_sort_ratio,
        score_cutoff=FUZZY_SCORE_CUTOFF,
        limit=None,
    )
    return {item_id for _, _, item_id in matches}


def find_artists(query: str) -> list[dict]:
    """Return the artists that `query` could mean, ordered by name.

    An exact name (ignoring case, accents and punctuation) returns only that
    artist. Otherwise returns every artist whose name contains `query` (SQL
    LIKE) or scores at least FUZZY_SCORE_CUTOFF against it. Only if that finds
    nothing, compares `query` with each word of each name.
    """
    query = query.strip()
    wanted = _normalize(query)
    if not wanted:
        return []

    artists = json.loads(execute_query("SELECT ArtistId, Name FROM Artist"))
    names = {a["ArtistId"]: _normalize(a["Name"] or "") for a in artists}

    # Without this, picking "Queen" from a list could match other names too
    # and ask the same question again.
    matched = {artist_id for artist_id, name in names.items() if name == wanted}

    if not matched:
        matched = _ids_containing(
            r"SELECT ArtistId AS id FROM Artist WHERE Name LIKE :pattern ESCAPE '\'",
            query,
        )
        matched |= _fuzzy_ids(wanted, names)

    if not matched:
        matched = _match_by_word(wanted, names)

    return sorted(
        (a for a in artists if a["ArtistId"] in matched), key=lambda a: a["Name"]
    )


def find_songs(query: str) -> list[int]:
    """Return the ids of every track whose title matches `query`, best first.

    Exact titles come first, then titles containing `query`, then other fuzzy
    matches. Only if there are none, compares `query` with each word of each
    title.
    """
    query = query.strip()
    wanted = _normalize(query)
    if not wanted:
        return []

    tracks = json.loads(execute_query("SELECT TrackId, Name FROM Track"))
    titles = {t["TrackId"]: _normalize(t["Name"]) for t in tracks}

    exact = {track_id for track_id, title in titles.items() if title == wanted}
    containing = _ids_containing(
        r"SELECT TrackId AS id FROM Track WHERE Name LIKE :pattern ESCAPE '\'",
        query,
    )
    matched = exact | containing | _fuzzy_ids(wanted, titles)
    if not matched:
        matched = _match_by_word(wanted, titles)

    def rank(track_id: int):
        tier = 0 if track_id in exact else 1 if track_id in containing else 2
        score = fuzz.token_sort_ratio(wanted, titles[track_id])
        return tier, -score, titles[track_id], track_id

    return sorted(matched, key=rank)


def _find_by_name(sql: str, name: str) -> list[dict]:
    """Return the rows of `sql` (`id`, `name`) whose name is `name`.

    Ignores case, accents and punctuation. This is not a fuzzy match.
    """
    wanted = _normalize(name)
    if not wanted:
        return []
    rows = json.loads(execute_query(sql))
    return [row for row in rows if _normalize(row["name"] or "") == wanted]


@tool
@handle_unavailable
def search_albums_by_artist(artist_name: str) -> str:
    """Search the store's albums by artist name. Spelling can be approximate.

    Returns JSON with a `status`:
    - "ok": one artist matched; `artist` and `albums` are set. If `albums` is
      empty, `message` says so.
    - "ambiguous": several artists matched. Show the user every name in
      `candidates`, ask which one they mean, then call this tool again with
      that exact name. Do not choose for them.
    - "not_found": no artist matched. Ask the user to check the name.
    """
    artists = find_artists(artist_name)

    if not artists:
        return not_found(
            f"No albums found for artist: {artist_name}", query=artist_name
        )
    if len(artists) > 1:
        result = {"status": "ambiguous", "candidates": [a["Name"] for a in artists]}
    else:
        artist = artists[0]
        albums = json.loads(
            execute_query(
                "SELECT Title FROM Album WHERE ArtistId = :artist_id ORDER BY Title",
                {"artist_id": artist["ArtistId"]},
            )
        )
        result = {
            "status": "ok",
            "artist": artist["Name"],
            "albums": [album["Title"] for album in albums],
        }
        if not albums:
            result["message"] = f"No albums found for artist: {artist['Name']}"

    return json.dumps(result, ensure_ascii=False)


@tool
@handle_unavailable
def search_songs_by_title(title: str) -> str:
    """Search the store's songs by title. Spelling can be approximate.

    Returns JSON with a `status`:
    - "ok": `songs` holds up to 10 matches, best first, each with its track_id,
      title, artist and album. `total_matches` counts all matches; if it is larger
      than the number of songs shown, tell the user there are more.
    - "not_found": no song matched. Ask the user to check the title.
    """
    track_ids = find_songs(title)
    if not track_ids:
        return not_found(f"No songs found with title: {title}", query=title)

    shown = track_ids[:MAX_SONG_RESULTS]
    params = {f"id{i}": track_id for i, track_id in enumerate(shown)}
    placeholders = ", ".join(f":{name}" for name in params)
    rows = json.loads(
        execute_query(
            "SELECT t.TrackId AS track_id, t.Name AS title, ar.Name AS artist, "
            "al.Title AS album "
            "FROM Track t "
            "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
            "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
            f"WHERE t.TrackId IN ({placeholders})",
            params,
        )
    )
    # SQL does not keep the ranked order, so restore it.
    by_id = {row["track_id"]: row for row in rows}

    return json.dumps(
        {
            "status": "ok",
            "total_matches": len(track_ids),
            "songs": [by_id[track_id] for track_id in shown],
        },
        ensure_ascii=False,
    )


@tool
@handle_unavailable
def search_tracks_by_artist(artist_name: str) -> str:
    """List an artist's tracks. Spelling of the name can be approximate.

    Returns JSON with a `status`:
    - "ok": `total_tracks` counts all the artist's tracks and `tracks` is a
      sample of up to 20, spread across albums. If there are none, `message`
      says so.
    - "ambiguous": several artists matched. Show the user every name in
      `candidates`, ask which one they mean, then call this tool again with
      that exact name. Do not choose for them.
    - "not_found": no artist matched. Ask the user to check the name.
    """
    artists = find_artists(artist_name)
    if not artists:
        return not_found(
            f"No tracks found for artist: {artist_name}", query=artist_name
        )
    if len(artists) > 1:
        return json.dumps(
            {"status": "ambiguous", "candidates": [a["Name"] for a in artists]},
            ensure_ascii=False,
        )

    artist = artists[0]
    # Takes every album's first track, then every second track, and so on.
    # COUNT(*) OVER () counts all rows, before LIMIT applies.
    rows = json.loads(
        execute_query(
            "SELECT t.TrackId AS track_id, t.Name AS title, al.Title AS album, "
            "COUNT(*) OVER () AS total, "
            "ROW_NUMBER() OVER (PARTITION BY al.AlbumId ORDER BY t.TrackId) AS n "
            "FROM Track t JOIN Album al ON al.AlbumId = t.AlbumId "
            "WHERE al.ArtistId = :artist_id "
            "ORDER BY n, al.Title, t.TrackId LIMIT :limit",
            {"artist_id": artist["ArtistId"], "limit": MAX_ARTIST_TRACKS},
        )
    )
    total = rows[0]["total"] if rows else 0
    for row in rows:
        del row["total"], row["n"]

    result = {
        "status": "ok",
        "artist": artist["Name"],
        "total_tracks": total,
        "tracks": rows,
    }
    if not rows:
        result["message"] = f"No tracks found for artist: {artist['Name']}"
    return json.dumps(result, ensure_ascii=False)


@tool
@handle_unavailable
def browse_songs_by_genre(genre: str) -> str:
    """Show sample songs in a genre, each by a different artist.

    Returns JSON with a `status`:
    - "ok": `tracks` holds one track each from up to 10 artists, starting with
      the artists who have the most tracks in the genre.
    - "not_found": no such genre. `available_genres` lists the valid names.
    """
    genre_sql = "SELECT GenreId AS id, Name AS name FROM Genre"
    genres = _find_by_name(genre_sql, genre)
    if not genres:
        available = sorted(row["name"] for row in json.loads(execute_query(genre_sql)))
        return not_found(
            f"No songs found for genre: {genre}",
            query=genre,
            available_genres=available,
        )

    # n = 1 keeps a single track per artist.
    rows = json.loads(
        execute_query(
            "WITH ranked AS ("
            "SELECT t.TrackId AS track_id, t.Name AS title, ar.Name AS artist, "
            "al.Title AS album, ar.ArtistId AS artist_id, "
            "ROW_NUMBER() OVER (PARTITION BY ar.ArtistId ORDER BY t.TrackId) AS n, "
            "COUNT(*) OVER (PARTITION BY ar.ArtistId) AS artist_tracks "
            "FROM Track t "
            "JOIN Album al ON al.AlbumId = t.AlbumId "
            "JOIN Artist ar ON ar.ArtistId = al.ArtistId "
            "WHERE t.GenreId = :genre_id) "
            "SELECT track_id, title, artist, album FROM ranked WHERE n = 1 "
            "ORDER BY artist_tracks DESC, artist, artist_id LIMIT :limit",
            {"genre_id": genres[0]["id"], "limit": MAX_GENRE_TRACKS},
        )
    )

    return json.dumps(
        {"status": "ok", "genre": genres[0]["name"], "tracks": rows}, ensure_ascii=False
    )


@tool
@handle_unavailable
def get_track_details(track_id: str) -> str:
    """Get the full details of one track by its ID.

    Returns JSON with a `status`:
    - "ok": `track` holds the title, artist, album, genre, media type,
      composer, duration, file size and price. Unknown values are null.
    - "not_found": no track has that ID.
    - "invalid_input": the ID is not a positive whole number.
    """
    number = parse_id(track_id)
    if number is None:
        return invalid_input("track_id", track_id)

    rows = json.loads(
        execute_query(
            "SELECT t.TrackId AS track_id, t.Name AS title, ar.Name AS artist, "
            "al.Title AS album, g.Name AS genre, m.Name AS media_type, "
            "t.Composer AS composer, t.Milliseconds AS duration_ms, "
            "t.Bytes AS size_bytes, t.UnitPrice AS unit_price "
            "FROM Track t "
            "LEFT JOIN Album al ON al.AlbumId = t.AlbumId "
            "LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId "
            "LEFT JOIN Genre g ON g.GenreId = t.GenreId "
            "LEFT JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId "
            "WHERE t.TrackId = :track_id",
            {"track_id": number},
        )
    )
    if not rows:
        return not_found(f"No track found with ID: {number}", track_id=number)

    return json.dumps({"status": "ok", "track": rows[0]}, ensure_ascii=False)
