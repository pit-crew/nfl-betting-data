import json
import sys
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

PATH = "nfl-history.csv"
API = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"
PLAYOFF_WEEKS = {1: "Wildcard", 2: "Division", 3: "Conference", 5: "Superbowl"}

now = datetime.now(timezone.utc)
season = now.year - 1 if now.month <= 2 else now.year

with open(PATH) as f:
    lines = f.read().strip().split("\n")
header, body = lines[0].split(","), [line.split(",") for line in lines[1:]]
if "spread_home" not in header:
    header.append("spread_home")
for f in body:
    f.extend([""] * (len(header) - len(f)))
known = {(f[1], f[2], f[4], f[7]): f for f in body}


def get_json(url):
    req = urllib.request.Request(url, headers={"accept": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def spread_home(event_id):
    """Closing spread for the home team (negative = home favoured), or '' if not known."""
    try:
        pc = get_json(f"{SUMMARY}?event={event_id}").get("pickcenter") or []
    except Exception as e:
        print(f"Warning: no spread for event {event_id}: {e}", file=sys.stderr)
        return ""
    for p in pc:
        if p.get("spread") is not None:
            return f"{float(p['spread']):g}"
    return ""


def et_date(iso):
    d = datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York"))
    return f"{d.month}/{d.day}/{d.year}"


weeks = [(2, n, str(n)) for n in range(1, 19)] + [(3, n, label) for n, label in PLAYOFF_WEEKS.items()]
rows, filled = [], 0
for season_type, n, label in weeks:
    url = f"{API}?dates={season}&seasontype={season_type}&week={n}&limit=100"
    events = get_json(url).get("events", [])
    for e in events:
        c = e["competitions"][0]
        if not c["status"]["type"]["completed"]:
            continue
        home = next(t for t in c["competitors"] if t["homeAway"] == "home")
        away = next(t for t in c["competitors"] if t["homeAway"] == "away")
        h, a = home["team"]["displayName"], away["team"]["displayName"]
        old = known.get((str(season), label, h, a))
        if old is not None:
            if not old[-1]:  # backfill a missing spread for this season
                old[-1] = spread_home(e["id"])
                filled += bool(old[-1])
            continue
        playoff = "TRUE" if season_type == 3 else "FALSE"
        rows.append((e["date"], [et_date(e["date"]), str(season), label, playoff, h,
                                 home["score"], away["score"], a, spread_home(e["id"])]))

if not rows and not filled and len(lines[0].split(",")) == len(header):
    print("No new final games.")
    sys.exit(0)
rows.sort(key=lambda r: r[0])
with open(PATH, "w") as f:
    f.write("\n".join(",".join(r) for r in [header] + body + [r for _, r in rows]) + "\n")
print(f"Added {len(rows)} game(s) and {filled} spread(s) to {PATH}.")
