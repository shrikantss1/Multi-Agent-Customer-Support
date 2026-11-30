"""Tests for the catalog tools, run against the real Chinook data."""

import json

import pytest

from src.db import database
from src.tools.catalog import (
    browse_songs_by_genre,
    find_artists,
    get_track_details,
    search_albums_by_artist,
    search_songs_by_title,
    search_tracks_by_artist,
)


def search(artist_name):
    return json.loads(search_albums_by_artist.invoke({"artist_name": artist_name}))


@pytest.mark.parametrize(
    "query, artist",
    [
        ("AC/DC", "AC/DC"),
        ("acdc", "AC/DC"),
        ("led zepln", "Led Zeppelin"),  # Dread Zeppelin is below the cutoff
        ("Floyd Pink", "Pink Floyd"),
        ("motley crue", "Mötley Crüe"),
        ("  led zeppelin ", "Led Zeppelin"),
    ],
)
def test_matching(query, artist):
    result = search(query)
    assert result["status"] == "ok"
    assert result["artist"] == artist
    assert result["albums"]


def test_several_matches_ask_the_user_to_choose():
    assert search("Zeppelin") == {
        "status": "ambiguous",
        "candidates": ["Dread Zeppelin", "Led Zeppelin"],
    }


def test_every_candidate_resolves_when_picked():
    for name in search("the")["candidates"]:
        assert [a["Name"] for a in find_artists(name)] == [name]


@pytest.mark.parametrize("query", ["xyzzy", "", "   ", "%", "_", "' OR 1=1 --"])
def test_no_match(query):
    assert search(query)["status"] == "not_found"


@pytest.mark.parametrize(
    "query, artists",
    [
        ("zepplin", ["Dread Zeppelin", "Led Zeppelin"]),
        ("sabath", ["Black Sabbath"]),
        ("metalica", ["Metallica"]),
    ],
)
def test_misspelled_partial_name(query, artists):
    names = [a["Name"] for a in find_artists(query)]
    assert set(artists) <= set(names)


def test_word_match_is_only_a_fallback():
    # "Queen" matches outright, so near words in other names are not added.
    assert [a["Name"] for a in find_artists("Queen")] == ["Queen"]


@pytest.mark.parametrize("query", ["teh", "the beatls", "zzp"])
def test_word_match_ignores_short_and_unrelated_queries(query):
    assert find_artists(query) == []


def search_songs(title):
    return json.loads(search_songs_by_title.invoke({"title": title}))


@pytest.mark.parametrize(
    "query, title",
    [
        ("Stairway To Heaven", "Stairway To Heaven"),
        ("stairway to heven", "Stairway To Heaven"),  # typo
        ("heaven to stairway", "Stairway To Heaven"),  # word order
        ("stairway", "Stairway To Heaven"),  # partial title
        ("stairwy", "Stairway To Heaven"),  # misspelled partial title
    ],
)
def test_song_matching(query, title):
    result = search_songs(query)
    assert result["status"] == "ok"
    assert result["songs"][0]["title"] == title


def test_song_results_include_artist_and_album():
    # The song is on several albums, and each one is listed.
    songs = search_songs("Stairway To Heaven")["songs"]
    assert ("Led Zeppelin", "IV") in [(s["artist"], s["album"]) for s in songs]
    assert all(isinstance(s["track_id"], int) for s in songs)
    assert len({song["album"] for song in songs}) == len(songs)


def test_song_results_are_capped_with_exact_titles_first():
    result = search_songs("love")
    assert len(result["songs"]) == 10
    assert result["total_matches"] > 10
    assert result["songs"][0]["title"].lower() == "love"


@pytest.mark.parametrize("query", ["xyzzyq", "", "   ", "%", "_", "' OR 1=1 --"])
def test_song_not_found(query):
    assert search_songs(query)["status"] == "not_found"


def call(tool, **args):
    return json.loads(tool.invoke(args))


def test_tracks_by_artist_gives_total_and_sample_across_albums():
    result = call(search_tracks_by_artist, artist_name="led zeppelin")
    assert result["artist"] == "Led Zeppelin"
    assert result["total_tracks"] == 114
    assert len(result["tracks"]) == 20
    assert len({track["album"] for track in result["tracks"]}) == 14


def test_tracks_by_artist_with_few_tracks():
    result = call(search_tracks_by_artist, artist_name="Aerosmith")
    assert result["total_tracks"] == len(result["tracks"]) == 15


def test_tracks_by_artist_without_tracks():
    result = call(search_tracks_by_artist, artist_name="Milton Nascimento & Bebeto")
    assert result["total_tracks"] == 0
    assert result["tracks"] == []


@pytest.mark.parametrize("name, artist", [("led zepln", "Led Zeppelin"), ("Floyd Pink", "Pink Floyd"), ("acdc", "AC/DC")])
def test_tracks_by_artist_accepts_approximate_names(name, artist):
    result = call(search_tracks_by_artist, artist_name=name)
    assert result["artist"] == artist


def test_tracks_by_artist_asks_the_user_to_choose():
    assert call(search_tracks_by_artist, artist_name="Zeppelin") == {
        "status": "ambiguous",
        "candidates": ["Dread Zeppelin", "Led Zeppelin"],
    }


@pytest.mark.parametrize("name", ["xyzzy", "", "%"])
def test_tracks_by_artist_not_found(name):
    assert call(search_tracks_by_artist, artist_name=name)["status"] == "not_found"


def test_genre_sample_has_one_track_per_artist():
    result = call(browse_songs_by_genre, genre="rock")
    assert result["genre"] == "Rock"
    assert len(result["tracks"]) == 10
    assert len({track["artist"] for track in result["tracks"]}) == 10


def test_genre_with_few_artists_returns_fewer_tracks():
    tracks = call(browse_songs_by_genre, genre="Opera")["tracks"]
    assert len(tracks) == 1


def test_unknown_genre_lists_the_valid_ones():
    result = call(browse_songs_by_genre, genre="polka")
    assert result["status"] == "not_found"
    assert len(result["available_genres"]) == 25


def test_track_details():
    assert call(get_track_details, track_id="1") == {
        "status": "ok",
        "track": {
            "track_id": 1,
            "title": "For Those About To Rock (We Salute You)",
            "artist": "AC/DC",
            "album": "For Those About To Rock We Salute You",
            "genre": "Rock",
            "media_type": "MPEG audio file",
            "composer": "Angus Young, Malcolm Young, Brian Johnson",
            "duration_ms": 343719,
            "size_bytes": 11170334,
            "unit_price": 0.99,
        },
    }


@pytest.mark.parametrize("track_id", ["999999", str(2**63 - 1)])
def test_unknown_track(track_id):
    result = call(get_track_details, track_id=track_id)
    assert result["status"] == "not_found"
    assert result["message"] == f"No track found with ID: {track_id}"


@pytest.mark.parametrize(
    "track_id", ["abc", "", "  ", "0", "-1", "1.5", "1 OR 1=1", "9" * 19, "9" * 5000]
)
def test_invalid_track_id(track_id):
    result = call(get_track_details, track_id=track_id)
    assert result["status"] == "invalid_input"
    assert "track_id" in result["message"]


@pytest.mark.parametrize(
    "tool, argument, message",
    [
        (search_albums_by_artist, "artist_name", "No albums found for artist: XYZQ"),
        (search_tracks_by_artist, "artist_name", "No tracks found for artist: XYZQ"),
        (search_songs_by_title, "title", "No songs found with title: XYZQ"),
        (browse_songs_by_genre, "genre", "No songs found for genre: XYZQ"),
    ],
)
def test_not_found_message(tool, argument, message):
    result = call(tool, **{argument: "XYZQ"})
    assert result["status"] == "not_found"
    assert result["message"] == message


def test_artist_without_albums_has_a_message():
    result = search("Milton Nascimento & Bebeto")
    assert result["albums"] == []
    assert result["message"] == "No albums found for artist: Milton Nascimento & Bebeto"


@pytest.mark.parametrize("genre", ["Rock", "Jazz", "Latin", "Opera"])
def test_genre_results_are_the_same_on_every_call(genre):
    first = browse_songs_by_genre.invoke({"genre": genre})
    assert all(browse_songs_by_genre.invoke({"genre": genre}) == first for _ in range(5))

    # A freshly loaded database gives the same answer too.
    database.get_engine.cache_clear()
    assert browse_songs_by_genre.invoke({"genre": genre}) == first


def test_genre_picks_each_artists_first_track():
    for track in call(browse_songs_by_genre, genre="Rock")["tracks"]:
        first = json.loads(
            database.execute_query(
                "SELECT MIN(t.TrackId) AS id FROM Track t "
                "JOIN Album al ON al.AlbumId = t.AlbumId "
                "JOIN Artist ar ON ar.ArtistId = al.ArtistId "
                "JOIN Genre g ON g.GenreId = t.GenreId "
                "WHERE ar.Name = :artist AND g.Name = 'Rock'",
                {"artist": track["artist"]},
            )
        )[0]["id"]
        assert track["track_id"] == first
