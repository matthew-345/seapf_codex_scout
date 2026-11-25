#!/bin/bash
DB=data/codex.db
LIMIT=${1:-40}

echo "=== 1. ITEMS BY STAGE ==="
sqlite3 -header -column $DB "select stage, count(*) as n from candidates group by 1 order by 2 desc;"

echo
echo "=== 2. READY FOR DEEPSEEK: downloaded, not yet classified (newest $LIMIT) ==="
sqlite3 -header -column $DB "select c.candidate_id as id, s.country, substr(c.title,1,70) as title, c.published_at from candidates c left join sources s on s.source_id=c.source_id where c.stage='fetched' and c.candidate_id not in (select candidate_id from classifications) order by c.candidate_id desc limit $LIMIT;"

echo
echo "=== 3. BACKLOG: passed the filter, text not downloaded yet, by country ==="
sqlite3 -header -column $DB "select coalesce(s.country,'(none)') as country, count(*) as waiting_to_download from candidates c left join sources s on s.source_id=c.source_id where c.stage='new' group by 1 order by 2 desc;"

echo
echo "=== 4. WHY ITEMS WERE DROPPED OR FAILED ==="
sqlite3 -header -column $DB "select stage, coalesce(failure_reason,'(none)') as reason, count(*) as n from candidates where stage in ('filtered','failed') group by 1,2 order by 3 desc limit 25;"

echo
echo "=== 5. SOURCES WITH THE MOST ITEMS READY OR WAITING ==="
sqlite3 -header -column $DB "select c.source_id as src, substr(s.name,1,40) as name, s.country, count(*) as n from candidates c left join sources s on s.source_id=c.source_id where c.stage in ('fetched','new') group by 1 order by 4 desc limit 15;"

sqlite3 -header -csv $DB "select c.candidate_id, s.country, c.title, c.url, c.published_at, c.stage from candidates c left join sources s on s.source_id=c.source_id where c.stage in ('fetched','new');" > review_list.csv
echo
echo "Saved review_list.csv (ready + backlog items). Open in Google Sheets or Excel."
