// Keyword search (BM25) over site/search/index.json, run in the visitor's browser.
// Same rules as src/pfpl/rag/browser_search.py; tests/test_browser_search.py checks that the
// two return the same passages. Copied to site/search/search.js by build_search_index.py.
(function (root) {
  "use strict";
  const strip = s => s.normalize("NFD").replace(/\p{Mn}/gu, "");
  const WORD = /[\p{L}\p{N}]+/gu;

  function words(s, stop) {
    const out = [];
    for (const w of s.toLowerCase().match(WORD) || []) {
      const a = strip(w);
      if (a.length >= 2 && !stop.has(a)) out.push(a);
    }
    return out;
  }

  function analyse(q, routing) {
    const qn = " " + strip(q.toLowerCase()).replace(/[^a-z0-9 ]/g, " ") + " ";
    const cities = []; let mufpp = false;
    for (const [city, aliases] of Object.entries(routing.city_aliases)) {
      if (aliases.some(a => qn.includes(" " + strip(a) + " "))) {
        if (city === "MUFPP") mufpp = true; else cities.push(city);
      }
    }
    if (mufpp && cities.includes("Milano") && !qn.includes(" milano ")) cities.splice(cities.indexOf("Milano"), 1);
    const oos = routing.out_of_scope_places.filter(p => qn.includes(" " + p + " "));
    return { cities, mufpp, out_of_scope: oos };
  }

  function open(index) {
    const stop = new Set(index.stopwords), qstop = new Set(index.question_words);
    const stem = w => w.length > 4 ? w.replace(/(he|hi|[aeio])$/, "") : w;
    const cityOf = index.passages.map(p => index.docs[p[0]].city);
    const n = index.lengths.length, P = index.bm25;

    function queryTerms(q) { return [...new Set(words(q, stop).filter(w => !qstop.has(w)).map(stem))]; }

    function scores(q) {
      const out = new Map();
      for (const t of queryTerms(q)) {
        const post = index.postings[t];
        if (!post) continue;
        const df = post.length / 2;
        const idf = Math.log((n - df + 0.5) / (df + 0.5) + 1);
        for (let i = 0; i < post.length; i += 2) {
          const pid = post[i], tf = post[i + 1], dl = index.lengths[pid];
          const s = idf * tf * (P.k1 + 1) / (tf + P.k1 * (1 - P.b + P.b * dl / P.avgdl));
          out.set(pid, (out.get(pid) || 0) + s);
        }
      }
      return out;
    }

    // Passage ids, best first; `cities` (optional) overrides the cities named in the question.
    function search(q, topK = 10, cities = null) {
      const info = analyse(q, index.routing);
      if (info.out_of_scope.length && !(cities && cities.length)) return { ids: [], info };
      const sc = scores(q);
      const ranked = allowed => [...sc.keys()]
        .filter(i => !allowed || allowed.has(cityOf[i]))
        .sort((a, b) => sc.get(b) - sc.get(a) || a - b);
      const named = cities && cities.length ? cities : info.cities;
      if (named.length <= 1) {
        const allowed = named.length ? new Set([...named, ...(info.mufpp ? ["MUFPP"] : [])]) : null;
        return { ids: ranked(allowed).slice(0, topK), info };
      }
      const buckets = [...named, ...(info.mufpp ? ["MUFPP"] : [])];
      const per = Math.max(2, Math.ceil(topK / buckets.length));
      const lists = buckets.map(c => ranked(new Set([c])).slice(0, per));
      const out = [];
      for (let r = 0; r < per; r++) for (const l of lists) if (r < l.length && !out.includes(l[r])) out.push(l[r]);
      return { ids: out.slice(0, topK), info };
    }

    // Query words found in a passage (for "words found" and highlighting).
    function found(q, pid) {
      return queryTerms(q).filter(t => {
        const post = index.postings[t] || [];
        for (let i = 0; i < post.length; i += 2) if (post[i] === pid) return true;
        return false;
      });
    }

    return { search, found, queryTerms, stem, stop, qstop, words: s => words(s, stop) };
  }

  const api = { open, analyse, strip };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PolicySearch = api;
})(this);
