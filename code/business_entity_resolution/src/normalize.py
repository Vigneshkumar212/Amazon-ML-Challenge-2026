"""Text normalisation for business names and addresses.

Everything here is hand-written rules (abbreviation maps, legal-suffix lists, state codes);
no external data is looked up. Works on polars DataFrames with columns
entity_id, business_name, business_address, country.

Output columns per record:
    name       cleaned full name (transliterated, lowercase, punctuation removed)
    name_core  name without legal suffixes / alt-name keywords (main matching field)
    name_alt   the part after an alt-name keyword ("X aka Y" -> core of "Y"), else ""
    name_pre   the part before an alt-name keyword, else ""
    name_ns    name_core with spaces removed and web-domain parts stripped
    addr       cleaned address with abbreviations canonicalised
    addr_nums  space-joined sorted unique tokens that contain a digit (house/plot numbers, PINs)
    script     1 if the original name had non-Latin script (e.g. Devanagari), else 0
"""
import os
import re

import polars as pl
from anyascii import anyascii

# ---------------------------------------------------------------- name rules
# Legal/organisational suffixes; removed to form the "core" name.
LEGAL = {
    "inc", "incorporated", "llc", "l", "ltd", "limited", "pvt", "private", "corp", "corporation",
    "co", "company", "llp", "plc", "lp", "pllc", "pc", "pa", "public", "the", "and",
    "sarl", "sas", "sasu", "sa", "eurl", "sci", "snc", "scop", "gie", "et", "cie",
    "pty", "gmbh", "ag", "opc",
    # anyascii forms of Devanagari legal words
    "praivet", "praiveta", "limited", "limitedd", "elelpi", "kmpni", "kampni", "karporesan",
}
# Keywords that introduce an alternative name ("X dba Y").
ALT_RE = (r"\b(?:aka|a k a|dba|d b a|fka|f k a|t a|trading as|doing business as|formerly"
          r"|formerly known as|also known as)\b")
# OCR-style digit->letter confusions, applied only inside tokens that also contain letters.
OCR = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "8": "b", "7": "t"})
WEB_RE = r"^www|(?:com|net|org|co in|in|fr|biz|info|co)$"

# ---------------------------------------------------------------- address rules
# Canonical short forms; applied token-by-token after punctuation removal.
ADDR_COMMON = {
    "street": "st", "str": "st", "road": "rd", "avenue": "ave", "av": "ave", "drive": "dr",
    "lane": "ln", "court": "ct", "boulevard": "blvd", "place": "pl", "circle": "cir",
    "terrace": "ter", "parkway": "pkwy", "highway": "hwy", "suite": "ste", "apartment": "apt",
    "building": "bldg", "floor": "fl", "north": "n", "south": "s", "east": "e", "west": "w",
    "number": "no", "near": "nr", "opposite": "opp", "square": "sq", "sector": "sec",
    "mount": "mt", "fort": "ft", "trail": "trl", "way": "wy", "point": "pt", "heights": "hts",
    "first": "1st", "second": "2nd", "third": "3rd", "cross": "crs", "main": "main",
    "colony": "col", "nagar": "ngr", "chowk": "chk", "marg": "mrg",
    "bombay": "mumbai", "madras": "chennai", "bangalore": "bengaluru", "gurgaon": "gurugram",
    "calcutta": "kolkata", "poona": "pune", "baroda": "vadodara", "mysore": "mysuru",
    "trivandrum": "thiruvananthapuram", "cochin": "kochi", "allahabad": "prayagraj",
    "gurgoan": "gurugram", "benares": "varanasi", "banaras": "varanasi",
}
ADDR_FR = {
    "rue": "r", "avenue": "av", "ave": "av", "boulevard": "bd", "blvd": "bd", "chemin": "ch",
    "allee": "all", "impasse": "imp", "place": "pl", "route": "rte", "saint": "st",
    "sainte": "ste", "quai": "q", "cours": "crs", "square": "sq", "residence": "res",
    "batiment": "bat", "bis": "b", "ter": "t", "numero": "no", "n": "no",
}
US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia",
    "kansas": "ks", "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md",
    "massachusetts": "ma", "michigan": "mi", "minnesota": "mn", "mississippi": "ms",
    "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv", "ohio": "oh",
    "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa", "tennessee": "tn", "texas": "tx",
    "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa", "wisconsin": "wi",
    "wyoming": "wy",
}
US_STATES_2W = {  # multi-word state names (replaced on the full string before tokenising)
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny",
    "north carolina": "nc", "north dakota": "nd", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "west virginia": "wv", "district of columbia": "dc",
}
IN_STATES = {
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br",
    "chhattisgarh": "cg", "chattisgarh": "cg", "goa": "ga", "gujarat": "gj", "haryana": "hr",
    "himachal pradesh": "hp", "jammu and kashmir": "jk", "jharkhand": "jh", "karnataka": "ka",
    "kerala": "kl", "madhya pradesh": "mp", "maharashtra": "mh", "manipur": "mn",
    "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl", "odisha": "od", "orissa": "od",
    "punjab": "pb", "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "tamilnadu": "tn",
    "telangana": "tg", "tripura": "tr", "uttar pradesh": "up", "uttarakhand": "uk",
    "uttaranchal": "uk", "west bengal": "wb", "delhi": "dl", "new delhi": "dl nd",
    "chandigarh": "ch", "puducherry": "py", "pondicherry": "py", "ladakh": "la",
    # anyascii forms of Indic-script state names seen in the data
    "mdhy prdes": "mp", "dilli": "dl", "nii dilli": "dl nd", "hriyana": "hr",
    "rajsthan": "rj", "gujrat": "gj", "maharastr": "mh", "karnatk": "ka", "telmgana": "tg",
    "tamilnadu": "tn", "uttr prdes": "up", "pscim bmgal": "wb", "bihar": "br",
    "tamil nadu": "tn", "kerl": "kl", "aamdhr prdes": "ap", "pmjab": "pb",
}
IN_STATE_CODE_ALIASES = {"ct": "cg", "ts": "tg", "or": "od", "ut": "uk", "del": "dl"}
# France: S1 always ends with the REGION, S2/S3 often use the DEPARTEMENT instead (like US state
# name vs code). Small hand-written map of the regions/departements present in the data.
FR_REGIONS = {
    "hauts de france": "reghdf", "pas de calais": "reghdf", "nord": "reghdf",
    "nouvelle aquitaine": "regnaq", "gironde": "regnaq",
    "pays de la loire": "regpdl", "loire atlantique": "regpdl",
}
NULL_TOKENS = r"\b(?:null|none|nan|n a)\b"


def _translit(s: pl.Expr) -> pl.Expr:
    """Transliterate any non-ASCII text (accents, Devanagari, Tamil...) to ASCII via anyascii."""
    return pl.when(s.str.contains(r"[^\x00-\x7F]")).then(
        s.map_elements(anyascii, return_dtype=pl.String)).otherwise(s)


def _basic(s: pl.Expr) -> pl.Expr:
    """Lowercase, unify '&'/'+' to 'and', strip punctuation to spaces, collapse whitespace."""
    s = s.str.to_lowercase()
    s = s.str.replace_all(r"<\s*null\s*>", " ")
    s = s.str.replace_all(r"[&+]", " and ")
    s = s.str.replace_all(r"(\w)'(\w)", "$1$2")          # l'angle -> langle, orelee's -> orelees
    s = s.str.replace_all(r"[^a-z0-9]+", " ")
    return s.str.replace_all(r"\s+", " ").str.strip_chars()


def _fix_ocr(tokens: str) -> str:
    """Replace digits by look-alike letters inside mixed alpha-numeric tokens (5ociety->society)."""
    out = []
    for t in tokens.split():
        if any(c.isdigit() for c in t) and sum(c.isalpha() for c in t) >= 2:
            t = t.translate(OCR)
        out.append(t)
    return " ".join(out)


def _strip_legal(s: pl.Expr) -> pl.Expr:
    """Drop legal suffix tokens anywhere in the name."""
    pat = r"\b(?:" + "|".join(sorted(LEGAL, key=len, reverse=True)) + r")\b"
    return s.str.replace_all(pat, " ").str.replace_all(r"\s+", " ").str.strip_chars()


# France-only name noise (v7). Found by comparing word rates in S2/S3 vs the clean S1 reference:
# business-type words appended to S2/S3 names that the S1 name (almost) never has.
FR_NAME_FIXES = os.environ.get("ER_FR_NAMES", "0") == "1"   # off for v1-v6 caches, on for _v7
FR_NAME_NOISE = {"participations", "holding", "distribution", "associes", "international",
                 "developpement", "groupe", "ei", "selarl", "sccv", "sca"}


def _fr_collapse_letters(s: pl.Expr) -> pl.Expr:
    """Join dotted legal forms that punctuation removal split into letters: s a r l -> sarl."""
    s = s.str.replace_all(r"\b([a-z]) ([a-z]) ([a-z]) ([a-z])\b", "$1$2$3$4")
    s = s.str.replace_all(r"\b([a-z]) ([a-z]) ([a-z])\b", "$1$2$3")
    return s.str.replace_all(r"\b([a-z]) ([a-z])\b", "$1$2")


def _strip_fr_noise(s: pl.Expr) -> pl.Expr:
    pat = r"\b(?:" + "|".join(sorted(FR_NAME_NOISE, key=len, reverse=True)) + r")\b"
    return s.str.replace_all(pat, " ").str.replace_all(r"\s+", " ").str.strip_chars()


def normalize_names(df: pl.DataFrame) -> pl.DataFrame:
    raw = pl.col("business_name").fill_null("")
    df = df.with_columns(
        pl.col("business_name").fill_null("").str.contains(
            r"[ऀ-෿؀-ۿ]").cast(pl.Int8).alias("script"),
        _basic(_translit(raw)).alias("_n"),
    )
    # fix OCR digit swaps (python per row, but only on rows that have a mixed token)
    df = df.with_columns(
        pl.when(pl.col("_n").str.contains(r"(?:[a-z][0-9]|[0-9][a-z])"))
        .then(pl.col("_n").map_elements(_fix_ocr, return_dtype=pl.String))
        .otherwise(pl.col("_n")).alias("name"))
    is_fr = (pl.col("country") == "France") if "country" in df.columns else pl.lit(False)
    if FR_NAME_FIXES:
        df = df.with_columns(pl.when(is_fr).then(_fr_collapse_letters(pl.col("name")))
                             .otherwise(pl.col("name")).alias("name"))
    # split on alt-name keyword (first occurrence)
    df = df.with_columns(
        pl.col("name").str.replace(ALT_RE + r".*$", "").str.strip_chars().alias("_pre"),
        pl.when(pl.col("name").str.contains(ALT_RE))
        .then(pl.col("name").str.replace(r"^.*?" + ALT_RE, "").str.strip_chars())
        .otherwise(pl.lit("")).alias("_alt"),
    )
    has_alt = pl.col("_alt") != ""
    df = df.with_columns(
        # core = name without keyword and legal suffixes; for alt names keep both halves
        _strip_legal(pl.col("name").str.replace_all(ALT_RE, " ")
                     .str.replace_all(r"\bwww\b|\s(?:com|net|org|biz|info)$", " ")).alias("name_core"),
        pl.when(has_alt).then(_strip_legal(pl.col("_alt"))).otherwise(pl.lit("")).alias("name_alt"),
        pl.when(has_alt).then(_strip_legal(pl.col("_pre"))).otherwise(pl.lit("")).alias("name_pre"),
    )
    if FR_NAME_FIXES:
        df = df.with_columns([pl.when(is_fr).then(_strip_fr_noise(pl.col(c))).otherwise(pl.col(c)).alias(c)
                              for c in ("name_core", "name_alt", "name_pre")])
    # no-space form, with web-domain parts removed (gillyardcreative.com -> gillyardcreative)
    df = df.with_columns(
        pl.col("name_core").str.replace_all(r"\bwww\b", " ")
        .str.replace(r"\b(?:com|net|org|co in|in|fr|biz|info)$", "")
        .str.replace_all(r"\s+", "").alias("name_ns"))
    return df.drop("_n", "_pre", "_alt")


def _addr_map_for(country: str) -> tuple[dict, dict]:
    """Return (phrase_map, token_map) for a country; unknown countries get the common map."""
    c = (country or "").lower()
    if c in ("us", "usa", "united states"):
        return US_STATES_2W, {**ADDR_COMMON, **US_STATES}
    if c == "india":
        phr = {k: v for k, v in IN_STATES.items()}
        return phr, {**ADDR_COMMON, **IN_STATE_CODE_ALIASES}
    if c == "france":
        return FR_REGIONS, {**ADDR_FR}
    return {}, dict(ADDR_COMMON)


def normalize_addresses(df: pl.DataFrame) -> pl.DataFrame:
    # "N°12" must become "no 12" BEFORE transliteration (anyascii turns ° into "deg" -> "ndeg12")
    raw = (pl.col("business_address").fill_null("")
           .str.replace_all(r"(?i)\bn\s*[°º]\s*", "no ").str.replace_all(r"[°º]", " "))
    base = _basic(_translit(raw))
    base = base.str.replace_all(NULL_TOKENS, " ")
    df = df.with_columns(base.alias("_a"))
    parts = []
    for country, part in df.partition_by("country", as_dict=True, maintain_order=True).items():
        country = country[0] if isinstance(country, tuple) else country
        phrase_map, token_map = _addr_map_for(country)
        a = pl.col("_a")
        for k in sorted(phrase_map, key=len, reverse=True):     # multi-word phrases first
            a = a.str.replace_all(r"\b" + k + r"\b", phrase_map[k])
        part = part.with_columns(a.alias("_a"))
        # token-level canonicalisation; drop filler tokens
        filler = ["no", "h", "hno", "door", "house", "unit", "po", "box", "p", "o", "d", "de",
                  "du", "des", "la", "le", "l", "of", "the", "and", "at", "addr", "address"]
        part = part.with_columns(
            pl.col("_a").str.split(" ").list.eval(
                pl.element().replace(token_map)).list.eval(
                pl.element().filter(~pl.element().is_in(filler) & (pl.element() != "")))
            .alias("_tok"))
        parts.append(part)
    df = pl.concat(parts)
    df = df.with_columns(
        pl.col("_tok").list.join(" ").alias("addr"),
        pl.col("_tok").list.eval(pl.element().filter(pl.element().str.contains(r"[0-9]")))
        .list.unique().list.sort().list.join(" ").alias("addr_nums"),
    )
    return df.drop("_a", "_tok")


def normalize(df: pl.DataFrame) -> pl.DataFrame:
    """Full normalisation of a source DataFrame (keeps entity_id and country)."""
    df = normalize_names(df)
    df = normalize_addresses(df)
    return df.select("entity_id", "country", "name", "name_core", "name_alt", "name_pre",
                     "name_ns", "addr", "addr_nums", "script")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    demo = pl.DataFrame({
        "entity_id": ["a", "b", "c", "d", "e", "f", "g"],
        "business_name": ["Deltakor aka Neify Fresh Tree LLC", "TECHNO & 8ROTHERS LTD",
                          "gíllyardcreativeethereum.com", "बॉम्बे स्काई बिल्डर्स प्राइवेट लिमिटेड",
                          "Cultural [5ociety]", "Marina Ecole France Sarl", "Jay Rea1ities"],
        "business_address": ["NY, WAPPINGER, 404 MALONEY RD", "H.NO 1C COURT ROAD, FLAT NO. 6, दिल्ली",
                             "10 Blossom Dr, Burnsville, North Carolina",
                             "C/O VINOD MANDLOI, FNO-108, KOLAR ROAD, BHOPAL, मध्य प्रदेश",
                             "#141 PEARL ST, NEW  LONDON, OH", "63 R. DE DIEPPE, LILLE, Hauts-de-France",
                             "Indiana, 12481 County Line Rd, <NULL>, Syracuse"],
        "country": ["US", "India", "US", "India", "US", "France", "US"],
    })
    pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(80)
    print(normalize(demo))
