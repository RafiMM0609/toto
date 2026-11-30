"""Verify Scout excerpts against independently retrieved public source pages."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from html.parser import HTMLParser
import http.client
import ipaddress
import json
import re
import socket
from urllib.parse import urljoin, urlsplit, urlunsplit

from pydantic import BaseModel, Field, ValidationError


MAX_SOURCES = 12
MAX_EVIDENCE_ITEMS = 24
MAX_PAGE_BYTES = 1_500_000


class Evidence(BaseModel):
    url: str = Field(max_length=2048)
    excerpt: str = Field(default="", max_length=500)
    claim: str = Field(default="", max_length=360)
    competitor: str = Field(default="", max_length=100)
    published: str = Field(default="", max_length=40)
    tool: str = Field(default="", max_length=80)


class PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "template", "noscript"}:
            self.hidden += 1
        if tag in {"br", "p", "div", "li", "td", "section", "article", "h1", "h2", "h3"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "template", "noscript"} and self.hidden:
            self.hidden -= 1
        if tag in {"p", "div", "li", "td", "section", "article", "h1", "h2", "h3"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _source_url(value: str) -> str:
    if any(ch.isspace() or ord(ch) < 32 or ch in '<>\\' for ch in value):
        raise ValueError("Invalid URL")
    parsed = urlsplit(value)
    ports = {"https": 443, "http": 80}
    if (parsed.scheme not in ports or not parsed.hostname or parsed.username is not None
            or parsed.port not in {None, ports[parsed.scheme]}):
        raise ValueError("Expected a public HTTP(S) source")
    host = parsed.hostname.encode("idna").decode()
    netloc = f"[{host}]" if ":" in host else host
    return urlunsplit((parsed.scheme, netloc, parsed.path or "/", parsed.query, ""))


def _page_text(url: str) -> str | None:
    """Fetch a bounded response, pinning each connection to a validated public address."""
    try:
        for _ in range(3):
            parsed = urlsplit(_source_url(url))
            port = 443 if parsed.scheme == "https" else 80
            addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
            ips = [ipaddress.ip_address(item[4][0]) for item in addresses]
            if not ips or any(not ip.is_global or ip.is_multicast for ip in ips):
                return None
            # Keep DNS rebinding from replacing the address between validation and connection.
            address = next((item[4][0] for item in addresses if item[0] == socket.AF_INET), addresses[0][4][0])
            connection_cls = http.client.HTTPSConnection if port == 443 else http.client.HTTPConnection
            with closing(connection_cls(parsed.hostname, port, timeout=4)) as connection:
                connection._create_connection = lambda _, timeout, source_address: socket.create_connection(
                    (address, port), timeout, source_address,
                )
                path = urlunsplit(("", "", parsed.path, parsed.query, ""))
                connection.request("GET", path, headers={"User-Agent": "MarketScout/0.1", "Accept": "text/html,text/plain"})
                with closing(connection.getresponse()) as response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.getheader("Location")
                        if not location:
                            return None
                        url = urljoin(url, location)
                        continue
                    media_type = response.headers.get_content_type()
                    if response.status != 200 or media_type not in {"text/html", "text/plain", "application/xhtml+xml"}:
                        return None
                    data = response.read(MAX_PAGE_BYTES)
                    text = data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
                    if media_type == "text/plain":
                        return _normalize(text)
                    parser = PageText()
                    parser.feed(text)
                    return _normalize("".join(parser.parts))
    except (OSError, ValueError, http.client.HTTPException, LookupError):
        return None
    return None


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_scout_packet(packet: str, provider: str, *, live_data: bool = True) -> tuple[str, list[dict]]:
    """Strip the proposed evidence block and attach independently checked results."""
    candidates = []
    blocks = list(re.finditer(r"```(?:scout-evidence|json)[^\S\n]*\n(.*?)```", packet, flags=re.DOTALL | re.IGNORECASE))
    for block in reversed(blocks):
        try:
            data = json.loads(block[1])
        except ValueError:
            data = None
        if isinstance(data, list) and all(isinstance(row, dict) and "url" in row for row in data):
            candidates = data
            packet = packet[:block.start()] + packet[block.end():]
            break

    grouped: dict[str, list[Evidence]] = {}
    seen = set()
    if live_data:
        for raw in candidates[:MAX_EVIDENCE_ITEMS]:
            try:
                item = Evidence.model_validate(raw)
                item.url = _source_url(item.url)
            except (ValidationError, ValueError):
                continue
            excerpt = _normalize(item.excerpt)
            if item.excerpt and len(excerpt) < 25:
                continue
            key = (item.url, excerpt, _normalize(item.claim), _normalize(item.competitor))
            if key in seen or (item.url not in grouped and len(grouped) >= MAX_SOURCES):
                continue
            seen.add(key)
            grouped.setdefault(item.url, []).append(item)

        # Preserve provider citations when the tool supplies URLs without verbatim text.
        for match in re.finditer(r"""https?://[^\s<>"'\[\]()`]+""", packet):
            if len(grouped) >= MAX_SOURCES:
                break
            try:
                url = _source_url(match[0].rstrip(".,;!"))
                if url not in grouped:
                    grouped[url] = [Evidence(url=url)]
            except (ValidationError, ValueError):
                continue

    rows = []
    if grouped:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for (url, items), text in zip(grouped.items(), pool.map(_page_text, grouped), strict=True):
                for item in items:
                    if text is None:
                        status = "unavailable"
                    elif not item.excerpt:
                        status = "no excerpt supplied"
                    else:
                        status = "excerpt matched" if _normalize(item.excerpt) in text else "excerpt not found"
                    rows.append({**item.model_dump(), "status": status, "provider": provider})

    guidance = (
        "VALIDATOR: Treat the Scout narrative as leads. Use matched excerpts as source evidence only "
        "when the excerpt supports the claim. Attribute individual user reports as anecdotes. "
        "Mark unsupported claims and unconfirmed dates as unverified. Do not treat a URL alone as evidence."
    )
    return f"{packet.strip()}\n\n{guidance}\n\n{json.dumps(rows, ensure_ascii=False)}", rows


def evidence_counts(rows: list[dict]) -> tuple[int, int]:
    return len({r["url"] for r in rows}), len({r["url"] for r in rows if r["status"] == "excerpt matched"})


def evidence_appendix(rows: list[dict]) -> str:
    lines = ["\n\n## Source Verification"]
    if not rows:
        return "\n".join(lines + ["", "No structured source excerpts were available for verification."])
    total, matched = evidence_counts(rows)
    lines.extend(["", f"{matched} of {total} unique sources had a matching excerpt.", ""])
    for row in rows:
        detail = " · ".join(" ".join(part.split()) for part in (row["claim"], row["competitor"], row["provider"], row["tool"]) if part)
        lines.append(f"- **{row['status'].capitalize()}** · {detail} — <{row['url']}>")
        if row["status"] == "excerpt matched":
            lines.append(f"\n> {' '.join(row['excerpt'].split())}\n")
    return "\n".join(lines)
