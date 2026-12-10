"""
Find the ESP32 robots on the hotspot.

Every address on the hotspot subnet is asked for /status. A reply that
is JSON containing "robot_id" is one of our robots.

Run this file on its own to list the boards:  python esp32_discovery.py
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

PORT = 80
HOTSPOT_PREFIX = "192.168.137."     # Windows mobile hotspot
SCAN_TIMEOUT_S = 2.5
SCAN_PASSES = 2                     # retry addresses that did not answer


def get_status(url, timeout=SCAN_TIMEOUT_S):
    """Return the /status JSON of one of our robots, otherwise None."""

    try:
        with requests.Session() as session:
            session.trust_env = False       # never send LAN traffic to a proxy
            response = session.get(url + "/status", timeout=timeout)

        data = response.json()

        if (
            response.status_code == 200
            and isinstance(data, dict)
            and "robot_id" in data
        ):
            return data

    except (requests.RequestException, ValueError):
        pass

    return None


def discover(on_found=None, skip=()):
    """
    Scan the hotspot. on_found(robot_id, url, status) is called as soon
    as each board replies. Addresses in skip are not asked.
    Returns {robot_id: "http://ip"}.
    """

    port = "" if PORT == 80 else f":{PORT}"
    waiting = [
        url for url in (
            f"http://{HOTSPOT_PREFIX}{host}{port}" for host in range(1, 255)
        )
        if url not in skip
    ]
    robots = {}

    with ThreadPoolExecutor(max_workers=64) as pool:
        for _ in range(SCAN_PASSES):
            jobs = {pool.submit(get_status, url): url for url in waiting}

            for job in as_completed(jobs):
                data = job.result()

                if data is None:
                    continue

                url = jobs[job]
                waiting.remove(url)
                robot_id = data["robot_id"]

                if robot_id in robots:
                    print(
                        f"[DISCOVERY WARNING] {robots[robot_id]} and {url} "
                        f"both use robot_id {robot_id}. Give each board "
                        "its own ID."
                    )
                    continue

                robots[robot_id] = url

                if on_found:
                    on_found(robot_id, url, data)

    return robots


if __name__ == "__main__":
    print("Scanning:", HOTSPOT_PREFIX + "x")
    boards = discover()

    for robot_id, url in sorted(boards.items()):
        print(f"robot_id {robot_id} -> {url}")

    print(f"{len(boards)} robot(s) found.")