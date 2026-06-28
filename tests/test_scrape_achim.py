from data.scrape_achim import decode_code, parse_config_file, RemoteConfigFile


def test_decode_known_n10_full():
    points = decode_code(10, '*45271836090936182745')
    assert len(points) == 20
    assert points[:4] == [(0, 4), (0, 5), (1, 2), (1, 7)]


def test_parse_known_n10_full_valid():
    remote = RemoteConfigFile('n10_full', 'http://example.invalid/n10_full', 10, 'full', False)
    rows = parse_config_file(remote, '*45271836090936182745')
    assert len(rows) == 1
    assert rows[0].valid, rows[0].reasons
