#!/usr/bin/env python3
"""
One-off driver: harvest recent papers across several themes to mine for
club project ideas. Same bypass as kaczmarz_run.py (scrapers called
directly, skipping the manager-level q-fin gate), but runs multiple
theme queries and dumps a per-theme JSON for a Discord digest.
"""
import os, sys, json, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scraper.arxiv_scraper import ArxivScraper
from scraper.openalex_scraper import OpenAlexScraper
from storage.database import Database
from analyzer.evaluator import PaperEvaluator
from pdf_processor.pdf_downloader import PDFDownloader
from graph.graph_builder import KnowledgeGraphBuilder

THEMES = {
    "llm_agents_markets": {
        "query": "large language model agents financial markets trading",
        "cats": ["q-fin.TR", "q-fin.ST", "cs.CL", "cs.LG", "cs.MA", "cs.GT"],
    },
    "rl_trading": {
        "query": "reinforcement learning trading market making",
        "cats": ["q-fin.TR", "q-fin.CP", "cs.LG", "stat.ML"],
    },
    "ts_foundation_models": {
        "query": "time series foundation model forecasting",
        "cats": ["cs.LG", "stat.ML", "q-fin.ST", "q-fin.PR", "eess.SP"],
    },
    "microstructure_orderbook": {
        "query": "limit order book deep learning price prediction",
        "cats": ["q-fin.TR", "q-fin.CP", "q-fin.ST", "cs.LG"],
    },
    "sentiment_altdata": {
        "query": "news sentiment alternative data stock prediction",
        "cats": ["q-fin.TR", "q-fin.PM", "q-fin.ST", "cs.CL", "cs.LG"],
    },
}

POOL_TARGET = 100         # per arXiv pull (relevance + newest)
TOP_DOWNLOAD = 12         # polite: cap PDF downloads across all themes
MIN_SCORE = 35            # low gate: evaluator is finance-tilted, rank by date

def main():
    db = Database(db_path="data/papers.db")
    arxiv = ArxivScraper()
    oa = OpenAlexScraper()
    evaluator = PaperEvaluator(backend="local")
    downloader = PDFDownloader(download_dir="data/pdfs")

    fields = ("title", "authors", "external_id", "pdf_url", "category",
              "published_date", "citations", "score", "hook",
              "breakthrough_summary", "concepts", "abstract")

    out = {"themes": {}}

    def harvest(query, cats):
        pool, seen = [], set()

        def add(papers):
            for p in papers:
                eid = p.get("external_id")
                if not eid or eid in seen:
                    continue
                seen.add(eid)
                pool.append(p)

        # 1) relevance-ranked arXiv pull
        add(arxiv.search(query=query, categories=cats, max_results=POOL_TARGET))
        time.sleep(3.0)  # arXiv politeness
        # 2) recency-ranked arXiv pull
        add(arxiv.search(query=query, categories=cats, max_results=POOL_TARGET,
                         sort_by="submittedDate"))
        time.sleep(3.0)
        # 3) OpenAlex relevance
        add(oa.search(query=query, min_citations=0, subfields=[],
                      max_results=30))
        return pool

    all_qualified = []
    only = [a for a in sys.argv[1:] if a in THEMES]
    selected = {k: THEMES[k] for k in only} if only else THEMES
    for name, cfg in selected.items():
        print(f"\n=== THEME: {name} :: {cfg['query']!r} ===")
        pool = harvest(cfg["query"], cfg["cats"])
        scored = []
        for p in pool:
            ev = evaluator.evaluate(p, query=cfg["query"])
            p.update(ev)
            p["score"] = ev.get("score", 0)
            p["_is_dl"] = db.is_pdf_downloaded(p["external_id"])
            scored.append(p)

        qualified = [p for p in scored if p["score"] >= MIN_SCORE]
        qualified.sort(key=lambda p: (p["score"], str(p.get("published_date", ""))),
                       reverse=True)
        rec = [p for p in qualified
               if str(p.get("published_date", ""))[:4] in ("2025", "2026")]
        rec.sort(key=lambda p: str(p.get("published_date", "")), reverse=True)
        print(f"[Pool] {len(pool)} candidates -> {len(qualified)} qualified, "
              f"{len(rec)} from 2025+")
        for i, p in enumerate(qualified[:10], 1):
            dl = "[DL]" if p["_is_dl"] else "    "
            print(f"  #{i} [{p['score']:>3}] {dl} {str(p.get('published_date','?'))[:10]} "
                  f"| {p.get('source','?')} | cites={p.get('citations', 0)}")
            print(f"      {p.get('title','')}")
        print("  -- freshest --")
        for i, p in enumerate(rec[:12], 1):
            dl = "[DL]" if p["_is_dl"] else "    "
            print(f"  +{i} [{p['score']:>3}] {dl} {str(p.get('published_date','?'))[:10]} "
                  f"| {p.get('title','')[:80]}")

        out["themes"][name] = {
            "query": cfg["query"],
            "pool": len(pool),
            "qualified": len(qualified),
            "top_by_score": [{k: p.get(k) for k in fields}
                             for p in qualified[:15]],
            "recent_2025_plus": [{k: p.get(k) for k in fields} for p in rec[:15]],
        }
        all_qualified.extend(qualified)

    # dedupe across themes, download the best un-downloaded PDFs
    seen_ids, dl_queue = set(), []
    all_qualified.sort(key=lambda p: (p["score"], str(p.get("published_date", ""))),
                       reverse=True)
    for p in all_qualified:
        eid = p["external_id"]
        if eid in seen_ids:
            continue
        seen_ids.add(eid)
        if not p["_is_dl"] and p.get("pdf_url"):
            dl_queue.append(p)
        if len(dl_queue) >= TOP_DOWNLOAD:
            break

    print(f"\n[Download] {len(dl_queue)} new PDFs queued (polite mode)...")
    n_ok = 0
    for p in dl_queue:
        pid = db.save_paper(p)
        db.save_evaluation(pid, p)
        path = downloader.download_pdf(p["pdf_url"], pid)
        if path and os.path.exists(path):
            db.update_local_pdf_path(pid, path)
            p["local_pdf_path"] = path
            p["_is_dl"] = True
            n_ok += 1
            print(f"  [OK] #{pid} {p.get('title','')[:70]}")
        else:
            print(f"  [--] failed: {p.get('title','')[:70]}")
        time.sleep(1.0)

    try:
        KnowledgeGraphBuilder(db).export_interactive_html()
        print("[Graph] data/graph.html refreshed")
    except Exception as e:
        print(f"[Graph] skipped: {e}")

    out["downloads_ok"] = n_ok
    out_path = "data/club_ideas_run.json"
    if os.path.exists(out_path):  # merge with previous run's themes
        try:
            prev = json.load(open(out_path))
            for k, v in prev.get("themes", {}).items():
                out["themes"].setdefault(k, v)
        except Exception:
            pass
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Done] data/club_ideas_run.json written "
          f"({sum(t['qualified'] for t in out['themes'].values())} qualified total, "
          f"{n_ok} new PDFs)")

if __name__ == "__main__":
    main()
