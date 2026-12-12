"""Feedback-conditioned retrieval. Only public topic labels go to arXiv."""
import hashlib
import re
from http.client import HTTPException
from typing import Literal
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from pydantic import Field
from openrse.contracts import Contract, KnowledgeSource

Topic = Literal["sequential recommendation", "self-attention", "popularity bias", "diversity",
                "representation learning", "personalization", "ranking", "contrastive learning"]

# Short reference notes, not claimed as full papers or live search results.
NOTES = [
    ("1808.09781", {"self-attention", "sequential recommendation", "personalization"},
     "SASRec uses causal self-attention to weight earlier items for next-item prediction."),
    ("2402.17152", {"ranking", "self-attention", "sequential recommendation"},
     "HSTU combines pointwise projections, history aggregation and gating for sequential recommendation."),
    ("2005.10242", {"representation learning", "contrastive learning"},
     "Alignment and uniformity distinguish positive-pair proximity from global spread of normalized embeddings."),
    ("1901.07555", {"diversity", "popularity bias", "personalization"},
     "Personalized reranking can balance relevance with long-tail exposure conditional on the user's history."),
    ("2602.12612v3", {"ranking", "diversity", "representation learning", "sequential recommendation"},
     "Self-EvolveRec studies how order swaps change rankings and target logits as a sequential model evolves."),
]


class Search(Contract):
    question: str = Field(min_length=8, max_length=500)
    topics: list[Topic] = Field(min_length=1, max_length=3)


def source(identifier, excerpt, origin):
    return KnowledgeSource(source="https://arxiv.org/abs/" + identifier, excerpt=excerpt,
                           sha256=hashlib.sha256(excerpt.encode()).hexdigest(), conditions=origin)


def retrieve(search, online):
    topics = set(search.topics)
    ranked = sorted(NOTES, key=lambda note: -len(topics & note[1]))
    offline = [source(key, note, "Local research note") for key, tags, note in ranked if topics & tags]
    state, found = "disabled", []
    query = 'all:recommendation AND (' + ' OR '.join('all:"' + t + '"' for t in sorted(topics)) + ')'
    if online:
        params = urlencode(dict(search_query=query, start=0, max_results=3, sortBy="relevance"))
        url = "https://export.arxiv.org/api/query?" + params
        try:
            with urlopen(Request(url, headers={"User-Agent": "OpenRSE/1.0"}), timeout=12) as response:
                feed = ElementTree.fromstring(response.read(256000))
            ns = "{http://www.w3.org/2005/Atom}"
            for entry in feed.findall(ns + "entry"):
                identifier = entry.findtext(ns + "id", "").rsplit("/", 1)[-1]
                if not re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", identifier):
                    continue
                title = entry.findtext(ns + "title", "").strip()
                abstract = entry.findtext(ns + "summary", "").strip()
                if title and abstract:
                    found.append(source(identifier, (title + "\n" + abstract)[:1350], "arXiv title and abstract"))
            state = "retrieved" if found else "empty"
        except (OSError, HTTPException, ValueError, ElementTree.ParseError) as exc:
            state = "unavailable:" + type(exc).__name__
    sources = {item.source: item for item in offline[:3]}
    sources.update({item.source: item for item in found})
    terms = set(re.findall(r"[a-z]{4,}", search.question.lower()))
    papers = sorted(sources.values(), key=lambda item: -len(
        terms.intersection(re.findall(r"[a-z]{4,}", item.excerpt.lower()))))
    return {"search": search.model_dump(), "public_query": query, "arxiv": state,
            "papers": [paper.model_dump() for paper in papers]}
