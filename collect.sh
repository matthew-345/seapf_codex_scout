OUT=handoff_output.md
: > "$OUT"
sec() { printf '\n### %s\n```\n' "$1" >> "$OUT"; }
end() { printf '```\n' >> "$OUT"; }
showfile() { sec "$1"; if [ -f "$1" ]; then cat "$1" >> "$OUT"; else echo "DOES NOT EXIST" >> "$OUT"; fi; end; }

sec "1. Repo tree"
find . -type f -not -path "./.venv/*" -not -path "*/__pycache__/*" -not -path "./data/texts/*" -not -path "./.git/*" | sort >> "$OUT"; end

sec "2. Line counts"
find . -name "*.py" -not -path "./.venv/*" | xargs wc -l | sort -n | tail -25 >> "$OUT"; end

showfile requirements.txt
showfile config/schema.yaml
showfile config/rubrics.yaml
showfile config/validation.yaml
showfile config/llm.yaml

sec "8. data/codex.db schema"
sqlite3 data/codex.db ".schema" >> "$OUT" 2>&1; end

sec "9. Function signatures"
grep -n "^def \|^class \|^    def " scout/db.py scout/config.py scout/fetch.py scout/registry.py >> "$OUT" 2>&1; end

showfile tools/run_scout.py
sec "10b. run_scout.py --help"
python tools/run_scout.py --help >> "$OUT" 2>&1; end

for f in scout/llm.py scout/classify.py scout/extract.py scout/validate.py; do showfile "$f"; done

sec "12. Database state"
sqlite3 data/codex.db "SELECT stage, COUNT(*) FROM candidates GROUP BY stage;" >> "$OUT" 2>&1
sqlite3 data/codex.db "SELECT COUNT(*) FROM classifications;" >> "$OUT" 2>&1
sqlite3 -header data/codex.db "SELECT source_id, name, country, tier, method FROM sources WHERE source_id IN (20, 37);" >> "$OUT" 2>&1; end

sample() {
  sec "13. Sample: $1"
  sqlite3 -header data/codex.db "SELECT * FROM candidates WHERE stage='fetched' AND $2 LIMIT 1;" >> "$OUT" 2>&1
  P=$(sqlite3 data/codex.db "SELECT text_path FROM candidates WHERE stage='fetched' AND $2 LIMIT 1;")
  echo "--- first 1500 chars of: $P" >> "$OUT"
  [ -n "$P" ] && head -c 1500 "$P" >> "$OUT" 2>&1
  end
}
sample "English" "language='en'"
sample "non-English" "language IS NOT NULL AND language<>'en'"
sample "PDF" "(url LIKE '%.pdf%' OR text_path LIKE '%pdf%')"

sec ".env.example (names only)"
[ -f .env.example ] && sed -E 's/=.*/=/' .env.example >> "$OUT" || echo "DOES NOT EXIST" >> "$OUT"; end

sec "15. pytest -q (last 15 lines)"
pytest -q 2>&1 | tail -15 >> "$OUT"; end

sec "16. One-line answers (fill in by hand)"
cat >> "$OUT" <<'EOF'
a. 13 test fixes touched production code or only tests: ???
b. Source of the 200k line figure: ???
c. Part 6 finished / not started: ???
EOF
end

echo "Wrote $OUT ($(wc -c < "$OUT") bytes)"
