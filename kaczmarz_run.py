#!/usr/bin/env python3
"""
One-off driver: use the QuantPaperBot engine to harvest recent/novel
Kaczmarz-algorithm papers. Same components as search_papers.py, but the
category gate is widened to numerical-analysis categories (Kaczmarz lives in
math.NA / cs.LG / stat.ML / math.OC, never q-fin).
"""
import os, sys, json, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scraper.arxiv_scraper import ArxivScraper
from scraper.openalex_scraper import OpenAlexScraper
from storage.database import Database
from analyzer.evaluator import PaperEvaluator
from pdf_processor.pdf_downloader import PDFDownloader
from graph.graph_builder import KnowledgeGraphBuilder

CATS = ["math.NA", "cs.LG", "stat.ML", "math.OC", "cs.DM", "math.PR",
        "cs.SY", "eess.SP", "math.ST", "cs.IT"]
QUERY = "kaczmarz"
POOL_TARGET = 100          # raw candidates before scoring
TOP_DOWNLOAD = 10          # polite: cap PDF downloads
MIN_SCORE = 55

def main():
    db = Database(db_path="data/papers.db")
    arxiv = ArxivScraper()
    oa = OpenAlexScraper()
    evaluator = PaperEvaluator(backend="local")
    downloader = PDFDownloader(download_dir="data/pdfs")

    pool, seen = [], set()

    def add(papers):
        for p in papers:
            eid = p.get("external_id")
            if not eid or eid in seen:
                continue
            seen.add(eid)
            p["is_downloaded"] = db.is_pdf_downloaded(eid)
            pool.append(p)

    # 1) relevance-ranked arXiv pull
    add(arxiv.search(query=QUERY, categories=CATS, max_results=POOL_TARGET))
    time.sleep(3.0)  # arXiv politeness
    # 2) recency-ranked arXiv pull (catches brand-new work relevance sort misses)
    add(arxiv.search(query=QUERY, categories=CATS, max_results=POOL_TARGET,
                     sort_by="submittedDate"))
    # 3) OpenAlex (no finance subfield restriction, citation-aware relevance)
    add(oa.search(query="Kaczmarz algorithm", min_citations=0,
                  subfields=[], max_results=40))

    print(f"[Pool] {len(pool)} unique candidates "
          f"(arXiv relevance + arXiv newest + OpenAlex)")

    scored = []
    for p in pool:
        ev = evaluator.evaluate(p, query=QUERY)
        p.update(ev)
        p["score"] = ev.get("score", 0)
        p["_is_dl"] = db.is_pdf_downloaded(p["external_id"])
        scored.append(p)

    qualified = [p for p in scored if p["score"] >= MIN_SCORE]
    # novelty+recency blend: relevance first, then publication date
    qualified.sort(key=lambda p: (p["score"], str(p.get("published_date", ""))),
                   reverse=True)
    print(f"[Score] {len(qualified)}/{len(scored)} scored >= {MIN_SCORE}")

    for i, p in enumerate(qualified[:20], 1):
        tier = "ELITE" if p["score"] >= 85 else ("NOTABLE" if p["score"] >= 70 else "SCREENED")
        dl = "[DL]" if p["_is_dl"] else "    "
        print(f"\n#{i} [{p['score']:>3}/100 - {tier}] {dl} {p.get('published_date','?')[:10]} "
              f"| {p.get('source','?')} | cites={p.get('citations', 0)}")
        print(f"    {p.get('title','')}")
        print(f"    Hook: {p.get('hook','')}")

    # 4) download top un-downloaded PDFs, record in DB, refresh graph
    to_dl = [p for p in qualified if not p["_is_dl"] and p.get("pdf_url")][:TOP_DOWNLOAD]
    print(f"\n[Download] {len(to_dl)} new PDFs queued (polite mode)...")
    for p in to_dl:
        pid = db.save_paper(p)
        db.save_evaluation(pid, p)
        path = downloader.download_pdf(p["pdf_url"], pid)
        if path and os.path.exists(path):
            db.update_local_pdf_path(pid, path)
            p["local_pdf_path"] = path
            p["_is_dl"] = True
            print(f"  [OK] #{pid} {p.get('title','')[:70]}")
        else:
            print(f"  [--] #{pid} failed: {p.get('title','')[:70]}")
        time.sleep(1.0)

    try:
        KnowledgeGraphBuilder(db).export_interactive_html()
        print("[Graph] data/graph.html refreshed")
    except Exception as e:
        print(f"[Graph] skipped: {e}")

    rec = [p for p in qualified
           if str(p.get("published_date", ""))[:4] in ("2024", "2025", "2026")]
    rec.sort(key=lambda p: str(p.get("published_date", "")), reverse=True)
    fields = ("title", "authors", "external_id", "pdf_url", "category",
              "published_date", "citations", "score", "hook",
              "breakthrough_summary", "concepts")
    with open("data/kaczmarz_run.json", "w") as f:
        json.dump({"top_by_score": [{k: p.get(k) for k in fields}
                                     for p in qualified[:25]],
                   "recent_2024_plus": [{k: p.get(k) for k in fields}
                                        for p in rec]}, f, indent=2)
    print(f"[Done] data/kaczmarz_run.json written ({len(qualified)} qualified, "
          f"{len(rec)} from 2024+)")

if __name__ == "__main__":
    main()
